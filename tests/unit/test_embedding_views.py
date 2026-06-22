"""Tests for multi-view embedding text and fused similarity ranking."""
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from src.reasoning.embedding_text import (
    combined_embedding_text,
    synthesize_embedding_views,
)
from src.reasoning.knowledge_loader import KnowledgeLoader


def test_synthesize_embedding_views_includes_three_passages():
    views = synthesize_embedding_views(
        "Burger",
        props={
            "category": "Food",
            "format": "Handheld",
            "meal_role": "StandaloneMeal",
            "contexts": ["street_food"],
            "visual_features": ["bun", "handheld"],
        },
    )
    assert "semantic" in views and "Burger" in views["semantic"]
    assert "visual" in views and "bun" in views["visual"]
    assert "functional" in views and "Handheld" in views["functional"]
    combined = combined_embedding_text(views)
    assert "Burger" in combined and "|" in combined


@pytest.fixture
def loader():
    with patch.object(KnowledgeLoader, "_load"):
        with patch.object(KnowledgeLoader, "_load_cultural_mappings"):
            with patch.object(KnowledgeLoader, "_load_embedding_profiles"):
                inst = KnowledgeLoader.__new__(KnowledgeLoader)
                inst.graph_path = "dummy.json"
                inst.nodes = {}
                inst._node_to_country = {}
                inst._country_type_index = {}
                inst._cultural_kb = {}
                inst._is_kb_format = False
                inst._label_to_type = {}
                inst._preferred_substitutions = []
                inst._substitution_rules = []
                inst._approved_mappings = []
                inst._source_property_inference = {}
                inst._visual_attributes_by_label = {}
                inst._culture_avoid = {}
                inst._cultural_types = set()
                inst._embedding_components = None
                inst._label_graph_embeddings = {}
                inst._label_graph_embedding_views = {}
                inst._label_embedding_text = {}
                inst._label_embedding_views_text = {}
                inst._embedding_profiles = {
                    "profiles": {
                        "burger": {
                            "semantic": "burger semantic",
                            "visual": "burger visual",
                            "functional": "burger functional",
                        },
                        "vada_pav": {
                            "semantic": "vada pav semantic",
                            "visual": "vada pav visual",
                            "functional": "vada pav functional",
                        },
                    },
                    "aliases": {"burger": "burger", "vada pav": "vada_pav"},
                }
                inst._graph_embedding_model = None
                inst._graph_embeddings_meta = {}
                inst._graph_knowledge = {}
                inst._part_of = {}
                inst._visual_inference = {}
                inst._scene_inference = {}
                inst._mappings_filename = "cultural_mappings.json"
                inst._rel_part_of = "PART_OF"
                return inst


def test_fused_ranking_prefers_matching_profile(loader):
    burger_views = {
        "semantic": np.array([1.0, 0, 0, 0, 0, 0, 0, 0]),
        "visual": np.array([1.0, 0, 0, 0, 0, 0, 0, 0]),
        "functional": np.array([1.0, 0, 0, 0, 0, 0, 0, 0]),
    }
    vada_views = {
        "semantic": np.array([0.9, 0.1, 0, 0, 0, 0, 0, 0]),
        "visual": np.array([0.85, 0.15, 0, 0, 0, 0, 0, 0]),
        "functional": np.array([0.88, 0.12, 0, 0, 0, 0, 0, 0]),
    }
    chapati_views = {
        "semantic": np.array([0.0, 0.0, 1.0, 0, 0, 0, 0, 0]),
        "visual": np.array([0.0, 0.0, 1.0, 0, 0, 0, 0, 0]),
        "functional": np.array([0.0, 0.0, 1.0, 0, 0, 0, 0, 0]),
    }
    loader._label_graph_embedding_views = {
        "burger": burger_views,
        "vada pav": vada_views,
        "chapati": chapati_views,
    }

    query_views = loader.build_query_embedding_views(
        "burger",
        source_properties={"format": "Handheld", "meal_role": "StandaloneMeal"},
        scene_context="street food",
    )
    encoded_query = {
        "semantic": burger_views["semantic"],
        "visual": burger_views["visual"],
        "functional": burger_views["functional"],
    }

    sim_vada = loader._fused_embedding_similarity(encoded_query, vada_views)
    sim_chapati = loader._fused_embedding_similarity(encoded_query, chapati_views)
    assert sim_vada > sim_chapati
    assert query_views
