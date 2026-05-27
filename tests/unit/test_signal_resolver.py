"""Tests for dynamic signal-based reasoning constraints."""
from unittest.mock import MagicMock

from src.reasoning.signal_resolver import (
    resolve_object_edit_context,
    score_cultural_types,
    substitution_fitness,
    validate_reasoning_for_object,
    _is_person_region,
    _caption_authoritative,
)


def _mock_loader():
    class _Node:
        def __init__(self, label, node_type):
            self.label = label
            self.type = node_type
            self.id = label

    loader = MagicMock()
    loader.find_node.side_effect = lambda label: {
        "temple": _Node("Temple", "ARCHITECTURE"),
        "saree": _Node("Saree", "CLOTHING"),
        "chapati": _Node("Chapati", "FOOD"),
        "peacock": _Node("Peacock", "ANIMAL"),
    }.get(str(label).lower())
    loader.get_label_to_type.return_value = {}
    loader.get_culture_of_node.return_value = "Unknown"
    return loader


def test_caption_authoritative_on_mismatch_flag():
    obj = {"quality_flags": ["detector_caption_mismatch"], "confidence": 0.9}
    assert _caption_authoritative(obj) is True


def test_person_region_from_detector_and_attributes():
    assert _is_person_region({"detector_label": "person"}) is True
    assert _is_person_region({"attributes": {"gender": "male"}}) is True
    assert _is_person_region({"label": "plate_sushi"}) is False


def test_resolve_wedding_couple_as_clothing_not_architecture():
    loader = _mock_loader()
    type_index = {
        "ARCHITECTURE": {"church", "temple", "palace", "aisle"},
        "CLOTHING": {"saree", "sherwani", "lehenga", "bride", "groom"},
    }
    obj = {
        "label": "bride_groom_walking",
        "detector_label": "person",
        "caption": "bride and groom walking down the aisle of a church",
        "quality_flags": ["detector_caption_mismatch"],
        "attributes": {"pose": "walking"},
    }
    context = resolve_object_edit_context(obj, "bride_groom_walking", loader, type_index)
    assert context.obj_type == "CLOTHING"
    assert context.is_person_region is True
    assert "ARCHITECTURE" not in context.allowed_target_types


def test_halloween_ghost_scores_symbol_not_food():
    loader = _mock_loader()
    type_index = {
        "FOOD": {"chapati", "vada", "pav", "food"},
        "SYMBOL": {"ghost", "inflatable", "pumpkin"},
        "FESTIVAL": {"halloween", "pongal", "festival"},
        "ANIMAL": {"bear", "polar"},
    }
    caption_tokens = {"ghost", "inflatable", "pumpkins"}
    label_tokens = {"araffe", "inflatable", "ghost"}
    scores = score_cultural_types(
        caption_tokens,
        label_tokens,
        type_index,
        caption_weight=3,
        label_weight=1,
    )
    assert scores.get("SYMBOL", 0) >= scores.get("FOOD", 0)


def test_validate_rejects_low_fitness_cross_type_transform():
    loader = _mock_loader()
    type_index = {
        "FOOD": {"chapati", "vada"},
        "ANIMAL": {"bear", "polar", "peacock"},
        "SYMBOL": {"ghost"},
    }
    obj = {
        "label": "white_polar_bear",
        "caption": "a white polar bear standing on snow",
        "quality_flags": ["detector_caption_mismatch"],
    }
    context = resolve_object_edit_context(obj, "white_polar_bear", loader, type_index)
    result = validate_reasoning_for_object(
        {
            "action": "transform",
            "target_object": "Chapati",
            "rationale": "white sweet dish",
            "confidence": 0.8,
        },
        obj=obj,
        context=context,
        source_label="white_polar_bear",
        candidate_labels=["Chapati", "Peacock"],
        kg_loader=loader,
        type_token_index=type_index,
    )
    assert result["action"] == "transform"
    assert result["target_object"] != "Chapati"
    assert result["target_object"] == "Peacock"


def test_substitution_fitness_prefers_signal_overlap():
    loader = _mock_loader()
    type_index = {"CLOTHING": {"saree", "hat", "jeans"}}
    from src.reasoning.signal_resolver import ObjectEditContext

    context = ObjectEditContext(
        obj_type="CLOTHING",
        source_culture="Unknown",
        allowed_target_types={"CLOTHING"},
        primary_signal_tokens={"cowboy", "hat", "jeans", "man"},
        is_person_region=True,
    )
    saree_fit = substitution_fitness(context, "Saree", loader, type_index)
    temple_fit = substitution_fitness(context, "Temple", loader, type_index)
    assert saree_fit >= temple_fit
