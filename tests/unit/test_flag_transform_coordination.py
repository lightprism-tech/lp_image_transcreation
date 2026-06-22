"""Flag-dominant scene coordination and approved-mapping guards."""

from unittest.mock import MagicMock

from src.reasoning.compound_label import approved_mapping_match_score
from src.reasoning.engine import _enforce_multi_object_coordination, _is_infographic_mode
from src.reasoning.kg_reasoning_support import (
    coordinate_flag_scene_transformations,
    is_flag_dominant_scene,
    resolve_flag_scene_adaptation,
    should_preserve_in_flag_dominant_scene,
)
from src.reasoning.schemas import Preservation, Transformation


def _flag_dominant_kg():
    loader = MagicMock()
    loader.get_label_to_type.return_value = {
        "someone_holding_toothbrush": "CLOTHING",
        "flag_us": "FLAG",
    }
    loader.get_compound_label_config.return_value = {
        "symbol_noise_tokens": ["toothbrush", "cell"],
        "person_signal_tokens": ["holding", "someone"],
    }
    loader._reasoning_knowledge = {
        "approved_mapping_rules": {
            "min_partial_token_overlap": 2,
            "min_partial_jaccard": 0.45,
            "weak_partial_tokens": ["holding", "someone"],
        },
        "scene_relations": {
            "flag_dominant": {
                "min_clip_flag_count": 1,
                "min_scene_token_overlap": 1,
                "scene_tokens": ["flag", "hand", "holding"],
                "preserve_rules": {
                    "caption_noise_tokens": ["toothbrush"],
                    "preserve_body_tokens": ["holding", "arm", "hand"],
                },
                "flag_edit_selection": {"max_flag_transforms": 1},
            }
        },
        "flag_substitution": {
            "scene_adaptation": {
                "scene": "hand-held flag outdoors",
                "elements": ["flag on pole"],
                "lighting": "natural daylight",
                "style": "photorealistic",
            }
        },
    }
    return loader


def test_enforce_multi_object_coordination_preserves_region_meta():
    item = Transformation(
        original_object="flag_us",
        original_type="FLAG",
        target_object="Indian Flag",
        rationale="test",
        confidence=0.95,
        object_id=1,
        bbox=[513, 104, 722, 299],
        placement="upper right of frame",
        size="medium region (~5% of image area)",
    )
    coordinated = _enforce_multi_object_coordination([item, item], {"scene": "outdoor"})
    assert len(coordinated) == 2
    assert coordinated[0].bbox == [513, 104, 722, 299]
    assert coordinated[0].placement == "upper right of frame"
    assert coordinated[0].object_id == 1


def test_weak_holding_partial_match_rejected():
    kg = _flag_dominant_kg()
    label = "someone_holding_toothbrush"
    tokens = set(label.replace("_", " ").split())
    mapping = {"source_element": "someone_holding_cell", "confidence": 0.9}
    score = approved_mapping_match_score(
        label,
        tokens,
        mapping["source_element"],
        mapping,
        kg_loader=kg,
    )
    assert score == 0.0


def test_flag_dominant_preserves_noisy_arm_label():
    kg = _flag_dominant_kg()
    scene_graph = {
        "scene": {"description": "hand holding american flag outdoors"},
        "objects": [
            {"id": 1, "detector_backend": "clip_flag_detector", "bbox": [10, 10, 100, 100]},
            {
                "id": 2,
                "label": "someone_holding_toothbrush",
                "class_name": "someone_holding_toothbrush",
                "bbox": [200, 200, 400, 500],
            },
        ],
        "quality_summary": {"flag_count": 2},
        "width": 1024,
        "height": 768,
    }
    assert is_flag_dominant_scene(scene_graph, kg)
    preserve, _ = should_preserve_in_flag_dominant_scene(
        scene_graph["objects"][1],
        scene_graph,
        kg,
    )
    assert preserve


def test_coordinate_flag_scene_keeps_single_primary_flag():
    kg = _flag_dominant_kg()
    scene_graph = {
        "scene": {"description": "person waving flag"},
        "objects": [
            {
                "id": 1,
                "detector_backend": "clip_flag_detector",
                "confidence": 0.9,
                "bbox": [100, 50, 400, 300],
            },
            {
                "id": 2,
                "detector_backend": "clip_flag_detector",
                "confidence": 0.7,
                "bbox": [10, 600, 80, 700],
            },
        ],
        "quality_summary": {"flag_count": 2},
        "width": 1024,
        "height": 768,
    }
    transforms = [
        Transformation(
            original_object="flag_main",
            original_type="FLAG",
            target_object="Indian Flag",
            rationale="primary",
            confidence=0.95,
            object_id=1,
            bbox=[100, 50, 400, 300],
            placement="center of frame",
        ),
        Transformation(
            original_object="flag_bg",
            original_type="FLAG",
            target_object="Indian Flag",
            rationale="secondary",
            confidence=0.9,
            object_id=2,
            bbox=[10, 600, 80, 700],
            placement="lower left of frame",
        ),
        Transformation(
            original_object="someone_holding_toothbrush",
            original_type="CLOTHING",
            target_object="Kurta",
            rationale="should drop",
            confidence=0.8,
            object_id=3,
        ),
    ]
    kept, preservations = coordinate_flag_scene_transformations(
        transforms,
        [],
        scene_graph["objects"],
        scene_graph,
        kg,
    )
    assert len(kept) == 1
    assert kept[0].object_id == 1
    assert any(p.original_object == "flag_bg" for p in preservations)
    assert any(p.original_object == "someone_holding_toothbrush" for p in preservations)


def test_flag_dominant_scene_uses_flag_adaptation_not_dhaba():
    kg = _flag_dominant_kg()
    scene_graph = {
        "scene": {"description": "hand holding flag"},
        "objects": [{"detector_backend": "clip_flag_detector"}],
        "quality_summary": {"flag_count": 1},
    }
    transforms = [
        Transformation(
            original_object="flag_us",
            original_type="FLAG",
            target_object="Indian Flag",
            rationale="test",
            confidence=0.95,
        )
    ]
    scene = resolve_flag_scene_adaptation(kg, "India", transforms, scene_graph=scene_graph)
    assert scene["scene"] == "hand-held flag outdoors"


def test_infographic_mode_off_when_flag_dominant():
    kg = _flag_dominant_kg()
    scene_graph = {
        "image_type": {"type": "social_media", "confidence": 0.9},
        "text": {"extracted": ["a"] * 8},
        "infographic_analysis": {"icon_cluster_count": 5},
        "scene": {"description": "hand holding national flag"},
        "objects": [{"detector_backend": "clip_flag_detector"}],
        "quality_summary": {"flag_count": 1},
    }
    assert not _is_infographic_mode(scene_graph, kg)
