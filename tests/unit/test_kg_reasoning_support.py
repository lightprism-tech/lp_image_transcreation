"""Unit tests for KG-first reasoning configuration."""

import pytest
from unittest.mock import MagicMock

from src.reasoning.kg_reasoning_support import (
    build_type_label_cues,
    collect_heuristic_tokens,
    resolve_flag_scene_adaptation,
    resolve_flag_substitution,
    resolve_target_flag_label,
)
from src.reasoning.schemas import Transformation


@pytest.fixture
def mock_kg_loader():
    loader = MagicMock()
    loader.get_label_to_type.return_value = {
        "burger": "FOOD",
        "kimono": "CLOTHING",
        "torii": "LANDMARK",
    }
    loader._substitution_rules = [
        {
            "target_culture": "India",
            "source_type": "FOOD",
            "source_tokens": ["burger", "pizza", "fries"],
        }
    ]
    loader._scene_inference = {
        "scene_token_rules": [
            {
                "target_culture": "India",
                "source_tokens": ["pancake", "breakfast"],
            }
        ]
    }
    loader._cross_culture_clothing = {
        "source_tokens": ["kimono", "japan", "japanese"],
    }
    loader.get_cross_culture_source_tokens.return_value = {"kimono", "japan", "japanese"}
    loader.get_nodes_by_type_and_culture.return_value = []
    loader.find_node.return_value = None
    loader._reasoning_knowledge = {
        "type_label_cues": {"building": "LANDMARK"},
        "flag_substitution": {
            "target_label_template": "{target_culture} Flag",
            "confidence": 0.95,
            "visual_attributes": {
                "shape": "flag on pole",
                "context": "{target_culture} national flag",
            },
        },
    }
    loader.get_visual_attributes.return_value = {
        "shape": "horizontal tricolor",
        "color": "saffron white green",
        "texture": "fabric",
        "context": "India national flag",
    }
    return loader


def test_build_type_label_cues_merges_kg_and_label_to_type(mock_kg_loader):
    cues = build_type_label_cues(mock_kg_loader)
    assert cues.get("building") == "LANDMARK"
    assert cues.get("burger") == "FOOD"
    assert cues.get("kimono") == "CLOTHING"


def test_collect_scene_override_tokens_from_substitution_rules(mock_kg_loader):
    tokens = collect_heuristic_tokens(mock_kg_loader, "scene_override", "India")
    assert "burger" in tokens
    assert "pancake" in tokens


def test_collect_infographic_cues_from_cross_culture(mock_kg_loader):
    tokens = collect_heuristic_tokens(mock_kg_loader, "infographic_cultural_cues", "India")
    assert "kimono" in tokens
    assert "japan" in tokens


def test_resolve_flag_substitution_uses_kg_template(mock_kg_loader):
    plan = resolve_flag_substitution(mock_kg_loader, "USA Flag", "India")
    assert plan["target_object"] == "India Flag"
    assert plan["visual_attributes"]["context"] == "India national flag"


def test_resolve_target_flag_label_uses_catalog_when_present(mock_kg_loader):
    catalog_node = MagicMock()
    catalog_node.label = "Indian Flag"
    mock_kg_loader.get_nodes_by_type_and_culture.return_value = [catalog_node]
    assert resolve_target_flag_label(mock_kg_loader, "India") == "Indian Flag"


def test_resolve_flag_scene_adaptation_for_flag_only_transforms(mock_kg_loader):
    mock_kg_loader._reasoning_knowledge["flag_substitution"]["scene_adaptation"] = {
        "scene": "hand-held flag outdoors",
        "elements": ["flag on pole"],
        "lighting": "natural daylight",
        "style": "photorealistic",
    }
    transforms = [
        Transformation(
            original_object="flag_us",
            original_type="FLAG",
            target_object="India Flag",
            rationale="test",
            confidence=0.95,
        )
    ]
    scene = resolve_flag_scene_adaptation(mock_kg_loader, "India", transforms)
    assert scene["scene"] == "hand-held flag outdoors"


def test_resolve_flag_scene_adaptation_flag_dominant_with_mixed_plan(mock_kg_loader):
    mock_kg_loader._reasoning_knowledge["scene_relations"] = {
        "flag_dominant": {
            "min_clip_flag_count": 1,
            "min_scene_token_overlap": 1,
            "scene_tokens": ["flag"],
        }
    }
    mock_kg_loader._reasoning_knowledge["flag_substitution"]["scene_adaptation"] = {
        "scene": "hand-held flag outdoors",
        "elements": ["flag on pole"],
        "lighting": "natural daylight",
        "style": "photorealistic",
    }
    scene_graph = {
        "scene": {"description": "waving flag"},
        "objects": [{"detector_backend": "clip_flag_detector"}],
        "quality_summary": {"flag_count": 1},
    }
    transforms = [
        Transformation(
            original_object="flag_us",
            original_type="FLAG",
            target_object="India Flag",
            rationale="test",
            confidence=0.95,
        ),
        Transformation(
            original_object="arm",
            original_type="CLOTHING",
            target_object="Kurta",
            rationale="noise",
            confidence=0.5,
        ),
    ]
    scene = resolve_flag_scene_adaptation(
        mock_kg_loader, "India", transforms, scene_graph=scene_graph
    )
    assert scene is not None
    assert scene["scene"] == "hand-held flag outdoors"
