"""Compound label rules load from cultural_mappings / graph, not reasoning.yaml."""
from pathlib import Path

import pytest

from src.reasoning.compound_label import (
    clothing_signal_tokens,
    is_clothing_dominant_label,
    pick_best_approved_mapping,
)
from src.reasoning.knowledge_loader import KnowledgeLoader


@pytest.fixture
def kg_loader(project_root):
    kg_path = project_root / "data" / "knowledge_base" / "countries_graph.json"
    if not kg_path.is_file():
        pytest.skip("countries_graph.json not generated")
    return KnowledgeLoader(str(kg_path))


def test_compound_label_config_loaded_from_kg(kg_loader):
    cfg = kg_loader.get_compound_label_config()
    assert cfg.get("enabled") is True
    assert "kimono" in [t.lower() for t in cfg.get("clothing_signal_tokens", [])]


def test_cross_culture_clothing_loaded_from_kg(kg_loader):
    cross = kg_loader.get_cross_culture_clothing()
    assert cross.get("target_culture") == "India"
    assert "Saree" in cross.get("target_elements", [])


def test_araffe_woman_kimono_prefers_saree_over_pret(kg_loader):
    approved = [
        {
            "id": "legacy_preferred_araffe_inflatable_ghost_india",
            "source_element": "araffe_inflatable_ghost",
            "target_element": "Pret",
            "target_country": "India",
            "confidence": 0.85,
            "mapping_type": "symbol",
        },
        {
            "id": "map_kimono_to_saree_india_festival",
            "source_element": "Kimono",
            "target_element": "Saree",
            "target_country": "India",
            "confidence": 0.88,
            "mapping_type": "traditional_clothing_equivalent",
        },
        {
            "id": "map_araffe_woman_kimono_to_saree_india",
            "source_element": "araffe_woman_kimono",
            "target_element": "Saree",
            "target_country": "India",
            "confidence": 0.93,
            "mapping_type": "traditional_clothing_equivalent",
        },
    ]
    best = pick_best_approved_mapping(
        "araffe_woman_kimono",
        approved,
        obj_type="CLOTHING",
        is_person_region=True,
        find_node=kg_loader.find_node,
        kg_loader=kg_loader,
    )
    assert best is not None
    assert best.get("target_element") == "Saree"


def test_clothing_tokens_from_kg_cross_culture(kg_loader):
    tokens = clothing_signal_tokens(kg_loader)
    assert "yukata" in tokens
    assert is_clothing_dominant_label(
        {"araffe", "woman", "kimono"},
        is_person_region=True,
        kg_loader=kg_loader,
    )


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parents[2]
