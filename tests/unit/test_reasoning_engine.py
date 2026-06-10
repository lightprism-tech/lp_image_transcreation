"""Pytest for reasoning engine: one test per method."""
import pytest
from unittest.mock import MagicMock, patch
from src.reasoning.engine import (
    CulturalReasoningEngine,
    _normalize_reasoning_result,
    _extract_food_terms_from_text,
    _build_scene_override_region,
    _recover_grounded_label,
    _prioritize_unused_candidates,
    _infer_cultural_type_from_kb_signals,
    _infer_type_from_label_cues,
    _resolve_obj_type_for_localized_edit,
    _dedupe_transformations_by_original,
    _ground_llm_target_to_kb,
    _reasoning_strategy,
    _build_catalog_reference_block,
    _target_in_kb_catalog,
    _enforce_catalog_grounded_target,
    _kg_first_approved_mapping_mode,
    _expand_kg_first_candidate_pool,
    _is_human_subject,
    _validate_reasoning_for_object,
    _reconcile_preservations_and_transformations,
    _select_scene_adaptation,
    _types_allow_transform,
)
from src.reasoning.schemas import (
    ReasoningInput,
    TranscreationPlan,
    Transformation,
    Preservation,
)


@pytest.fixture
def mock_loader():
    return MagicMock()


@pytest.fixture
def mock_llm():
    return MagicMock()


@pytest.fixture
def engine_with_mocks(mock_loader, mock_llm, tmp_path):
    (tmp_path / "dummy.json").write_text("{}")
    with patch("src.reasoning.engine.KnowledgeLoader", return_value=mock_loader), \
         patch("src.reasoning.engine.LLMClient", return_value=mock_llm):
        engine = CulturalReasoningEngine(str(tmp_path / "dummy.json"))
        engine.kg_loader = mock_loader
        engine.llm_client = mock_llm
        mock_loader.get_cultural_types.return_value = set()
        mock_loader.get_avoid_list.return_value = []
        mock_loader.get_label_to_type.return_value = {}
        mock_loader.get_candidates_from_kb.return_value = []
        mock_loader.get_preferred_substitution.return_value = None
        mock_loader.get_transcreation_candidates.return_value = []
        mock_loader.get_style_priors.return_value = None
        mock_loader.get_sensitivity_notes.return_value = []
        mock_loader.get_kb_entry.return_value = None
        mock_loader.get_all_labels.return_value = []
        mock_loader.get_scene_candidates.return_value = [
            {
                "name": "Street Market",
                "elements": ["market stalls"],
                "lighting": "natural",
                "style": "vibrant",
            }
        ]
        mock_loader.rank_candidates_by_embedding.side_effect = lambda _q, cands: list(cands)
        mock_loader.find_approved_mapping.return_value = None
        mock_loader.infer_source_properties.return_value = {}
        mock_loader.filter_candidates_by_properties.side_effect = lambda cands, *_a, **_k: list(cands)
        mock_loader.rank_candidates_hybrid.side_effect = lambda _q, cands, *_a, **_k: list(cands)
        mock_loader.get_candidates_by_scope_traversal.return_value = []
        mock_llm.generate_candidates.return_value = []
        engine._type_token_index = {
            "FOOD": {"burger", "samosa", "biryani", "sushi"},
            "CLOTHING": {"saree", "hat", "jeans", "bride", "groom"},
            "LANDMARK": {"taj", "temple", "fort"},
        }
        return engine


def test_cultural_reasoning_engine_init_creates_loader_and_client(tmp_path):
    (tmp_path / "kg.json").write_text('{"nodes": [], "edges": []}')
    with patch("src.reasoning.engine.LLMClient"):
        engine = CulturalReasoningEngine(str(tmp_path / "kg.json"))
        assert engine.kg_loader is not None
        assert engine.llm_client is not None


def test_analyze_image_returns_transcreation_plan(engine_with_mocks, mock_loader, mock_llm):
    mock_loader.find_node.return_value = None
    mock_loader.get_nodes_by_type_and_culture.return_value = []
    mock_llm.generate_reasoning.return_value = {"action": "preserve", "rationale": "OK"}
    inp = ReasoningInput(scene_graph={"objects": [{"label": "Tree"}]}, target_culture="India")
    plan = engine_with_mocks.analyze_image(inp)
    assert isinstance(plan, TranscreationPlan)
    assert plan.target_culture == "India"


def test_analyze_image_transformation_action(engine_with_mocks, mock_loader, mock_llm):
    mock_node = MagicMock()
    mock_node.type = "FOOD"
    mock_node.id = "F_1"
    mock_loader.find_node.return_value = mock_node
    mock_loader.get_culture_of_node.return_value = "USA"
    mock_loader.get_candidates_from_kb.return_value = ["Sushi"]
    mock_loader.get_nodes_by_type_and_culture.return_value = []
    mock_llm.generate_reasoning.return_value = {
        "action": "transform",
        "target_object": "Sushi",
        "rationale": "Fit",
        "confidence": 0.9,
    }
    inp = ReasoningInput(
        scene_graph={"objects": [{"label": "Burger", "id": 1}]},
        target_culture="Japan",
    )
    plan = engine_with_mocks.analyze_image(inp)
    assert len(plan.transformations) == 1
    assert plan.transformations[0].original_object == "Burger"
    assert plan.transformations[0].target_object == "Sushi"
    assert plan.transformations[0].confidence == 0.9
    assert len(plan.preservations) == 0


def test_analyze_image_preservation_action(engine_with_mocks, mock_loader, mock_llm):
    mock_loader.find_node.return_value = None
    mock_loader.get_nodes_by_type_and_culture.return_value = []
    mock_llm.generate_reasoning.return_value = {"action": "preserve", "rationale": "Universal"}
    inp = ReasoningInput(
        scene_graph={"objects": [{"label": "Tree", "id": 1}]},
        target_culture="India",
    )
    plan = engine_with_mocks.analyze_image(inp)
    assert len(plan.preservations) == 1
    assert plan.preservations[0].original_object == "Tree"
    assert len(plan.transformations) == 0


def test_analyze_image_skips_objects_without_label(engine_with_mocks, mock_llm):
    inp = ReasoningInput(
        scene_graph={"objects": [{"id": 1}, {"label": "Car", "id": 2}]},
        target_culture="Japan",
    )
    mock_llm.generate_reasoning.return_value = {"action": "preserve", "rationale": "OK"}
    plan = engine_with_mocks.analyze_image(inp)
    assert mock_llm.generate_reasoning.call_count == 0
    assert plan.preservations[0].original_object == "Car"


def test_analyze_image_uses_class_name_fallback(engine_with_mocks, mock_loader, mock_llm):
    mock_loader.find_node.return_value = None
    mock_loader.get_nodes_by_type_and_culture.return_value = []
    mock_llm.generate_reasoning.return_value = {"action": "preserve", "rationale": "OK"}
    inp = ReasoningInput(
        scene_graph={"objects": [{"class_name": "Bicycle", "id": 1}]},
        target_culture="India",
    )
    plan = engine_with_mocks.analyze_image(inp)
    assert len(plan.preservations) == 1
    assert plan.preservations[0].original_object == "Bicycle"


def test_construct_prompt_contains_object_and_culture(engine_with_mocks):
    prompt = engine_with_mocks._construct_prompt(
        obj_label="Burger",
        obj_type="FOOD",
        source_culture="USA",
        target_culture="Japan",
        candidates=["Sushi", "Ramen"],
        context="A meal scene",
        avoid_list=["pork"],
        reasoning_strategy="kg_first",
    )
    assert "Burger" in prompt
    assert "FOOD" in prompt
    assert "USA" in prompt
    assert "Japan" in prompt
    assert "Sushi" in prompt or "Ramen" in prompt
    assert "pork" in prompt
    assert "transform" in prompt.lower()
    assert "preserve" in prompt.lower()
    assert "KG-first planning rubric" in prompt
    assert "Never invent a new target_object" in prompt


def test_analyze_image_uses_llm_candidates_when_kb_missing(engine_with_mocks, mock_loader, mock_llm):
    mock_loader.find_node.return_value = None
    mock_loader.get_candidates_from_kb.return_value = []
    mock_loader.get_nodes_by_type_and_culture.return_value = []
    mock_llm.generate_candidates.return_value = ["Samosa", "Biryani"]
    mock_llm.generate_reasoning.return_value = {"action": "preserve", "rationale": "KB-first"}
    inp = ReasoningInput(scene_graph={"objects": [{"label": "Burger"}]}, target_culture="India")
    plan = engine_with_mocks.analyze_image(inp)
    assert len(plan.transformations) == 0
    assert len(plan.preservations) == 1
    assert "preserved" in plan.preservations[0].rationale.lower()
    assert mock_llm.generate_candidates.call_count == 0


def test_analyze_image_prefers_kb_candidates_before_llm(engine_with_mocks, mock_loader, mock_llm):
    mock_loader.find_node.return_value = None
    mock_loader.get_candidates_from_kb.return_value = ["Samosa", "Biryani"]
    mock_loader.get_nodes_by_type_and_culture.return_value = []
    mock_llm.generate_reasoning.return_value = {
        "action": "transform",
        "target_object": "Samosa",
        "rationale": "KB grounded",
        "confidence": 0.9,
    }
    inp = ReasoningInput(scene_graph={"objects": [{"label": "Burger"}]}, target_culture="India")
    plan = engine_with_mocks.analyze_image(inp)
    assert len(plan.transformations) == 1
    assert plan.transformations[0].target_object == "Samosa"
    assert mock_llm.generate_candidates.call_count == 0


def test_normalize_reasoning_result_grounds_non_candidate_target():
    result = _normalize_reasoning_result(
        reasoning_result={
            "action": "transform",
            "target_object": "Traditional Japanese Sushi platter",
            "rationale": "culture fit",
            "confidence": 0.7,
        },
        candidates=["Sushi", "Ramen"],
        original_label="Burger",
    )
    assert result["action"] == "transform"
    assert result["target_object"] == "Sushi"


def test_normalize_reasoning_result_preserve_sets_original_target():
    result = _normalize_reasoning_result(
        reasoning_result={"action": "preserve", "target_object": "Sushi", "confidence": "oops"},
        candidates=["Sushi"],
        original_label="Burger",
    )
    assert result["action"] == "preserve"
    assert result["target_object"] == "Burger"
    assert result["confidence"] == 0.0


def test_extract_food_terms_from_text_uses_dynamic_mapping():
    terms = _extract_food_terms_from_text(
        "Weekly count of pizzas and burgers sold",
        label_to_type={"pizza": "FOOD", "burger": "FOOD", "bicycle": "SPORT"},
        kb_entry=None,
    )
    assert "pizza" in terms
    assert "burger" in terms
    assert "bicycle" not in terms


def test_build_region_replacements_uses_kg_candidates_and_llm_choice(engine_with_mocks, mock_loader, mock_llm):
    mock_loader.get_label_to_type.return_value = {"pizza": "FOOD"}
    mock_loader.get_kb_entry.return_value = None
    mock_loader.get_preferred_substitution.return_value = None
    mock_loader.get_candidates_from_kb.return_value = ["samosa", "kachori"]
    # LLM chooses best grounded target candidate.
    mock_llm.generate_reasoning.return_value = {"target_food": "kachori"}
    inp = ReasoningInput(
        scene_graph={
            "image_type": {"type": "infographic"},
            "objects": [],
            "scene": {"description": "worksheet"},
            "text": {
                "full_text": "Number of pizzas sold Monday Tuesday",
                "extracted": [
                    {"text": "Monday", "bbox": [10, 10, 80, 40]},
                    {"text": "Tuesday", "bbox": [10, 50, 80, 80]},
                    {"text": "Number of pizzas sold", "bbox": [100, 5, 300, 35]},
                ],
            },
        },
        target_culture="India",
    )
    region = engine_with_mocks.build_region_replacements(inp)
    assert len(region) == 2
    assert all(r["new"] == "kachori icon" for r in region)


def test_analyze_image_strict_mode_skips_full_scene_override_for_photo_like_input(mock_loader, mock_llm, tmp_path):
    (tmp_path / "dummy.json").write_text("{}")
    with patch("src.reasoning.engine.KnowledgeLoader", return_value=mock_loader), \
         patch("src.reasoning.engine.LLMClient", return_value=mock_llm):
        engine = CulturalReasoningEngine(str(tmp_path / "dummy.json"), strict_mode=True)
        engine.kg_loader = mock_loader
        engine.llm_client = mock_llm
        mock_loader.get_cultural_types.return_value = set()
        mock_loader.get_avoid_list.return_value = []
        mock_loader.get_label_to_type.return_value = {}
        mock_loader.get_candidates_from_kb.return_value = []
        mock_loader.get_preferred_substitution.return_value = None
        mock_loader.get_style_priors.return_value = None
        mock_loader.get_sensitivity_notes.return_value = []
        mock_loader.get_kb_entry.return_value = None
        mock_llm.generate_candidates.return_value = []
        mock_llm.generate_reasoning.return_value = {"action": "preserve", "rationale": "No grounded candidates"}

        inp = ReasoningInput(
            scene_graph={
                "image_type": {"type": "other"},
                "scene": {"description": "a young tiger cub in the wild"},
                "objects": [],
                "text": {"extracted": [], "full_text": ""},
            },
            target_culture="Japan",
        )
        plan = engine.analyze_image(inp)

    assert plan.region_replace == []
    assert (plan.scene_adaptation or {}).get("override_mode") == "none"
    assert (plan.scene_adaptation or {}).get("override_reason") == "disabled_for_photo_like_image_type"


def test_strict_infographic_scene_override_adds_scene_transformation(mock_loader, mock_llm, tmp_path):
    (tmp_path / "dummy.json").write_text("{}")
    with patch("src.reasoning.engine.KnowledgeLoader", return_value=mock_loader), \
         patch("src.reasoning.engine.LLMClient", return_value=mock_llm):
        engine = CulturalReasoningEngine(str(tmp_path / "dummy.json"), strict_mode=True)
        engine.kg_loader = mock_loader
        engine.llm_client = mock_llm
        mock_loader.get_scene_candidates.return_value = [
            {"name": "Fort", "elements": ["Fort details"], "lighting": "natural", "style": "vibrant"}
        ]
        mock_loader.get_cultural_types.return_value = set()
        mock_loader.get_avoid_list.return_value = []
        mock_loader.get_label_to_type.return_value = {}
        mock_loader.get_candidates_from_kb.return_value = []
        mock_loader.get_preferred_substitution.return_value = None
        mock_loader.get_style_priors.return_value = None
        mock_loader.get_sensitivity_notes.return_value = []
        mock_loader.get_kb_entry.return_value = None
        mock_llm.generate_candidates.return_value = []
        mock_llm.generate_reasoning.return_value = {"action": "preserve", "rationale": "No grounded candidates"}

        inp = ReasoningInput(
            scene_graph={
                "image_type": {"type": "infographic"},
                "scene": {"description": "Japan infographic elements"},
                "objects": [{"label": "bench", "confidence": 0.8}],
                "text": {"extracted": [], "full_text": ""},
            },
            target_culture="India",
        )
        plan = engine.analyze_image(inp)

    assert plan.transformations
    assert plan.transformations[0].original_type == "SCENE"
    assert plan.transformations[0].target_object == "India cultural environment"
    assert plan.region_replace


def test_scene_override_region_infers_canvas_from_text_and_object_boxes():
    scene_graph = {
        "objects": [{"bbox": [704.1, 950.0, 1714.2, 1643.8]}],
        "text": {
            "regions": [{"bbox": [2706.0, 5196.0, 4421.0, 5271.0]}],
        },
    }

    region = _build_scene_override_region(
        scene_graph,
        "India",
        {"scene": "Fort", "elements": ["Fort details", "India local context"]},
    )

    assert region["bbox"] == [0, 0, 4421, 5271]
    assert region["new"] == "India Fort cultural infographic with Fort details, India local context"


def test_prioritize_unused_candidates_moves_used_targets_to_end():
    candidates = ["Taj Mahal", "Biryani", "Red Fort"]
    ranked = _prioritize_unused_candidates(candidates, {"Taj Mahal"})
    assert ranked[0] in {"Biryani", "Red Fort"}
    assert ranked[-1] == "Taj Mahal"


def test_normalize_reasoning_result_prefers_unused_candidate():
    result = _normalize_reasoning_result(
        reasoning_result={
            "action": "transform",
            "target_object": "Taj Mahal",
            "confidence": 0.9,
            "rationale": "iconic",
        },
        candidates=["Taj Mahal", "Biryani", "Samosa"],
        original_label="plate_sushi",
        used_targets={"Taj Mahal"},
    )
    assert result["action"] == "transform"
    assert result["target_object"] == "Biryani"


def test_reasoning_strategy_defaults_to_llm_first():
    assert _reasoning_strategy() == "llm_first"


@patch("src.reasoning.engine.get_policy", return_value="invalid_strategy")
def test_reasoning_strategy_invalid_value_falls_back_to_llm_first(mock_get_policy):
    assert _reasoning_strategy() == "llm_first"


def test_build_catalog_reference_block_lists_candidates():
    block = _build_catalog_reference_block(["Samosa", "Vada Pav", "Dosa"])
    assert "Samosa" in block
    assert "catalog reference" in block.lower()


def test_target_in_kb_catalog_accepts_graph_node():
    loader = MagicMock()
    loader.find_node.return_value = MagicMock(label="Samosa")
    assert _target_in_kb_catalog("Samosa", loader, "FOOD", "India") is True


def test_enforce_catalog_grounded_target_rejects_unknown_label():
    loader = MagicMock()
    loader.find_node.return_value = None
    loader.get_nodes_by_type_and_culture.return_value = []
    with pytest.raises(ValueError, match="Non-KG target"):
        _enforce_catalog_grounded_target(
            action="transform",
            target="Not In Catalog",
            kg_loader=loader,
            obj_type="FOOD",
            target_culture="India",
        )


def test_kg_first_approved_mapping_mode_defaults_to_candidate_boost():
    assert _kg_first_approved_mapping_mode() == "candidate_boost"


def test_expand_kg_first_candidate_pool_adds_catalog_fallbacks():
    loader = MagicMock()
    loader.get_nodes_by_type_and_culture.return_value = [
        MagicMock(label="Samosa"),
        MagicMock(label="Vada Pav"),
        MagicMock(label="Dosa"),
        MagicMock(label="Idli"),
        MagicMock(label="Chapati"),
    ]
    expanded = _expand_kg_first_candidate_pool(
        ["Biryani"],
        kg_loader=loader,
        obj_type="FOOD",
        target_culture="India",
    )
    assert len(expanded) >= 5
    assert expanded[0] == "Biryani"


def test_kg_first_object_reasoning_uses_candidate_boost_not_short_circuit():
    engine = CulturalReasoningEngine.__new__(CulturalReasoningEngine)
    engine.kg_loader = MagicMock()
    engine.llm_client = MagicMock()
    engine.debug_plan = False
    engine.strict_mode = False
    engine._debug_trace = {"raw_plan": [], "normalized_plan": [], "kg_selections": []}
    engine._resolve_approved_mapping_transform = MagicMock(
        return_value={
            "action": "transform",
            "target_object": "Vada Pav",
            "rationale": "approved",
            "confidence": 0.9,
        }
    )
    engine._collect_kb_candidate_pool = MagicMock(return_value=(["Samosa", "Vada Pav"], []))
    engine._construct_prompt = MagicMock(return_value="prompt")
    engine.llm_client.generate_reasoning.return_value = {
        "action": "transform",
        "target_object": "Samosa",
        "rationale": "better scene fit",
        "confidence": 0.8,
    }

    with patch("src.reasoning.engine._kg_first_approved_mapping_mode", return_value="candidate_boost"):
        result, candidates, _ = engine._run_kg_first_object_reasoning(
            obj={"label": "burger"},
            obj_label="burger",
            source_obj_label="burger",
            obj_type="FOOD",
            source_culture="USA",
            target_culture="India",
            grounded_hint=None,
            avoid_list=[],
            scene_context="street food",
            used_targets=set(),
            has_local_edit_region=True,
            context="street food scene",
            style_priors=None,
            sensitivity_notes=[],
        )

    engine._resolve_approved_mapping_transform.assert_not_called()
    assert result["target_object"] == "Samosa"
    assert candidates == ["Samosa", "Vada Pav"]


def test_llm_first_object_reasoning_skips_approved_mapping_short_circuit():
    engine = CulturalReasoningEngine.__new__(CulturalReasoningEngine)
    engine.kg_loader = MagicMock()
    engine.llm_client = MagicMock()
    engine.debug_plan = False
    engine.strict_mode = False
    engine._debug_trace = {"raw_plan": [], "normalized_plan": [], "kg_selections": []}
    engine._resolve_approved_mapping_transform = MagicMock(
        return_value={
            "action": "transform",
            "target_object": "Vada Pav",
            "rationale": "approved",
            "confidence": 0.9,
        }
    )
    engine._collect_kb_candidate_pool = MagicMock(return_value=(["Samosa", "Vada Pav"], []))
    engine._construct_prompt = MagicMock(return_value="prompt")
    engine.llm_client.generate_reasoning.return_value = {
        "action": "preserve",
        "target_object": "burger",
        "rationale": "keep",
        "confidence": 0.4,
    }

    result, candidates, _ = engine._run_llm_first_object_reasoning(
        obj={"label": "burger"},
        obj_label="burger",
        source_obj_label="burger",
        obj_type="FOOD",
        source_culture="USA",
        target_culture="India",
        grounded_hint=None,
        avoid_list=[],
        scene_context="street food",
        used_targets=set(),
        has_local_edit_region=True,
        context="street food scene",
        style_priors=None,
        sensitivity_notes=[],
    )

    engine._resolve_approved_mapping_transform.assert_not_called()
    assert result is not None
    assert candidates == ["Samosa", "Vada Pav"]


def test_ground_llm_target_to_kb_maps_fuzzy_llm_name():
    loader = MagicMock()
    loader.find_node.return_value = None
    loader.rank_candidates_by_embedding.return_value = ["Taj Mahal", "Red Fort"]
    grounded = _ground_llm_target_to_kb(
        "taj mahal monument",
        loader,
        ["Taj Mahal", "Red Fort", "Chapati"],
    )
    assert grounded == "Taj Mahal"


def test_infer_type_from_label_cues_maps_building_to_landmark(project_root):
    from src.reasoning.knowledge_loader import KnowledgeLoader

    kg_path = project_root / "data" / "knowledge_base" / "countries_graph.json"
    if not kg_path.is_file():
        pytest.skip("countries_graph.json not generated")
    loader = KnowledgeLoader(str(kg_path))
    obj = {
        "label": "illustration_japanese_building",
        "caption": "illustration of a japanese building with a tree",
        "semantic_type": "symbol",
    }
    assert (
        _infer_type_from_label_cues(obj, "illustration_japanese_building", loader)
        == "LANDMARK"
    )


def test_infer_cultural_type_from_kb_signals_ignores_stopword_food_matches():
    obj = {
        "label": "illustration_japanese_building",
        "caption": "illustration of a japanese building with a tree and a tree in front of it",
        "semantic_type": "symbol",
    }
    type_index = {
        "FOOD": {"a", "and", "in", "on", "burger"},
        "LANDMARK": {"building", "taj", "mahal"},
    }
    inferred = _infer_cultural_type_from_kb_signals(obj, type_index)
    assert inferred == "LANDMARK"


def test_infer_cultural_type_from_kb_signals_uses_dynamic_type_tokens():
    obj = {
        "label": "plate_sushi",
        "caption": "there is a plate of sushi with a bowl of sauce on it",
        "semantic_type": "icon",
    }
    type_index = {
        "FOOD": {"sushi", "biryani", "samosa", "plate"},
        "LANDMARK": {"taj", "mahal", "fort"},
    }
    inferred = _infer_cultural_type_from_kb_signals(obj, type_index)
    assert inferred == "FOOD"


def test_recover_grounded_label_rejects_embedding_without_token_overlap(monkeypatch):
    monkeypatch.setattr(
        "src.reasoning.engine.get_policy_int",
        lambda key, default=0: 2 if key == "grounding_min_embedding_token_overlap" else 1,
    )
    class _Node:
        def __init__(self, label, node_type):
            self.label = label
            self.type = node_type
            self.id = label

    loader = MagicMock()
    loader.get_all_labels.return_value = ["Chapati", "Ninja", "Samurai"]
    loader.find_node.side_effect = lambda label: {
        "chapati": _Node("Chapati", "FOOD"),
        "ninja": _Node("Ninja", "SYMBOL"),
        "samurai": _Node("Samurai", "SYMBOL"),
    }.get(label.lower())
    loader.rank_candidates_by_embedding.return_value = ["Chapati", "Ninja"]

    obj = {
        "label": "red_fan",
        "caption": "a decorative red folding fan on white background",
        "semantic_type": "icon",
        "bbox": [10, 10, 100, 100],
    }
    grounded = _recover_grounded_label(
        obj,
        loader,
        exclude_scope_types=True,
        allowed_types={"FOOD"},
    )
    assert grounded is None


def test_recover_grounded_label_excludes_country_nodes_for_localized_icons():
    class _Node:
        def __init__(self, label, node_type):
            self.label = label
            self.type = node_type
            self.id = label

    loader = MagicMock()
    loader.get_all_labels.return_value = ["Japan", "Sushi", "Taj Mahal"]
    loader.find_node.side_effect = lambda label: {
        "japan": _Node("Japan", "COUNTRY"),
        "sushi": _Node("Sushi", "FOOD"),
        "taj mahal": _Node("Taj Mahal", "LANDMARK"),
    }.get(label.lower())
    loader.rank_candidates_by_embedding.return_value = ["Sushi"]

    obj = {
        "label": "plate_sushi",
        "caption": "plate of sushi on a table",
        "bbox": [10, 10, 100, 100],
    }
    grounded = _recover_grounded_label(obj, loader, exclude_scope_types=True)
    assert grounded == "Sushi"


def test_resolve_obj_type_avoids_country_node_type_for_bbox_icons():
    class _Node:
        def __init__(self, label, node_type):
            self.label = label
            self.type = node_type
            self.id = label

    loader = MagicMock()
    loader.find_node.return_value = _Node("Japan", "COUNTRY")
    loader.get_culture_of_node.return_value = "Japan"
    loader.get_label_to_type.return_value = {}

    obj = {
        "label": "Japan",
        "caption": "plate of sushi with sauce",
        "semantic_type": "icon",
        "bbox": [1, 2, 3, 4],
    }
    obj_type, _ = _resolve_obj_type_for_localized_edit(
        obj=obj,
        source_label="Japan",
        kg_loader=loader,
        type_token_index={"FOOD": {"sushi", "sauce", "plate"}, "LANDMARK": {"fort"}},
    )
    assert obj_type == "FOOD"


def test_is_human_subject_detects_person_detector_and_attributes():
    assert _is_human_subject({"detector_label": "person", "label": "bench"}, "bench") is True
    assert _is_human_subject({"attributes": {"gender": "male"}, "label": "man_cowboy_hat"}, "man_cowboy_hat") is True
    assert _is_human_subject({"label": "plate_sushi"}, "plate_sushi") is False


def test_resolve_obj_type_human_subject_avoids_architecture_from_church_caption():
    class _Node:
        def __init__(self, label, node_type):
            self.label = label
            self.type = node_type
            self.id = label

    loader = MagicMock()
    loader.find_node.return_value = None
    loader.get_label_to_type.return_value = {}
    loader.get_culture_of_node.return_value = "Unknown"

    obj = {
        "label": "bride_groom_walking",
        "detector_label": "person",
        "caption": "bride and groom walking down the aisle of a church",
        "quality_flags": ["detector_caption_mismatch"],
    }
    obj_type, _ = _resolve_obj_type_for_localized_edit(
        obj=obj,
        source_label="bride_groom_walking",
        kg_loader=loader,
        type_token_index={
            "ARCHITECTURE": {"church", "temple", "palace"},
            "CLOTHING": {"saree", "sherwani", "lehenga"},
        },
    )
    assert obj_type == "CLOTHING"


def test_validate_reasoning_rejects_architecture_target_for_human_subject():
    class _Node:
        def __init__(self, label, node_type):
            self.label = label
            self.type = node_type
            self.id = label

    loader = MagicMock()
    loader.find_node.side_effect = lambda label: {
        "temple": _Node("Temple", "ARCHITECTURE"),
        "saree": _Node("Saree", "CLOTHING"),
    }.get(str(label).lower())

    obj = {
        "label": "bride_groom_walking",
        "detector_label": "person",
        "caption": "bride and groom walking down the aisle of a church",
        "quality_flags": ["detector_caption_mismatch"],
    }
    result = _validate_reasoning_for_object(
        {
            "action": "transform",
            "target_object": "Temple",
            "rationale": "Use a mandap as the central architectural element",
            "confidence": 0.85,
        },
        obj=obj,
        obj_type="CLOTHING",
        source_label="bride_groom_walking",
        candidate_labels=["Saree", "Temple"],
        kg_loader=loader,
        is_human=True,
    )
    assert result["action"] == "transform"
    assert result["target_object"] == "Saree"
    assert "Temple" not in result["target_object"]


def test_reconcile_preservations_drops_conflicts_with_transformations():
    transformations = [
        Transformation(
            original_object="bride_groom_walking",
            original_type="CLOTHING",
            target_object="Saree",
            rationale="localized attire",
            confidence=0.8,
        )
    ]
    preservations = [
        Preservation(
            original_object="bride_groom_walking",
            rationale="keep couple",
        )
    ]
    reconciled = _reconcile_preservations_and_transformations(transformations, preservations)
    assert reconciled == []


def test_select_scene_adaptation_prefers_context_overlap():
    candidates = [
        {"name": "Fort", "elements": ["Fort details"]},
        {"name": "Street Market", "elements": ["vendors", "market stalls"]},
    ]
    selected = _select_scene_adaptation(
        "bride and groom walking down a market street",
        candidates,
    )
    assert selected["name"] == "Street Market"


def test_types_allow_transform_enforces_compatibility_matrix():
    assert _types_allow_transform("CLOTHING", "CLOTHING") is True
    assert _types_allow_transform("CLOTHING", "ARCHITECTURE") is False
    assert _types_allow_transform("FOOD", "FOOD") is True


def test_infer_type_from_label_cues_maps_ghost_and_bear(project_root):
    from src.reasoning.knowledge_loader import KnowledgeLoader

    kg_path = project_root / "data" / "knowledge_base" / "countries_graph.json"
    if not kg_path.is_file():
        pytest.skip("countries_graph.json not generated")
    loader = KnowledgeLoader(str(kg_path))
    assert (
        _infer_type_from_label_cues(
            {"label": "araffe_inflatable_ghost"},
            "araffe_inflatable_ghost",
            loader,
        )
        == "SYMBOL"
    )
    assert (
        _infer_type_from_label_cues(
            {"label": "white_polar_bear"},
            "white_polar_bear",
            loader,
        )
        == "ANIMAL"
    )


def test_dedupe_transformations_by_original():
    items = [
        Transformation(
            original_object="red_origami_bird",
            original_type="SYMBOL",
            target_object="Peacock",
            rationale="a",
            confidence=0.8,
        ),
        Transformation(
            original_object="red_origami_bird",
            original_type="SYMBOL",
            target_object="Taj Mahal",
            rationale="b",
            confidence=0.8,
        ),
    ]
    deduped = _dedupe_transformations_by_original(items)
    assert len(deduped) == 1
    assert deduped[0].target_object == "Peacock"


class TestFlagDirectSubstitution:
    """Verify clip_flag_detector objects bypass KB and get direct flag mapping."""

    @patch("src.reasoning.engine.CulturalReasoningEngine._run_llm_first_object_reasoning")
    @patch("src.reasoning.engine.CulturalReasoningEngine._run_kg_first_object_reasoning")
    def test_flag_objects_get_direct_substitution(self, mock_kg_first, mock_llm_first):
        """Flag objects should produce a transformation without calling the LLM."""
        engine = CulturalReasoningEngine.__new__(CulturalReasoningEngine)
        engine.kg_loader = MagicMock()
        engine.kg_loader.find_node.return_value = None
        engine.kg_loader.get_scene_candidates.return_value = [
            {"name": "Indian Market", "elements": ["vendors"], "lighting": "natural", "style": "vibrant"}
        ]
        engine.kg_loader.get_avoid_list.return_value = []
        engine.kg_loader.get_style_priors.return_value = {}
        engine.kg_loader.get_sensitivity_notes.return_value = []
        engine.kg_loader.get_all_labels.return_value = []
        engine.kg_loader.get_visual_attributes.return_value = {}
        engine.kg_loader.resolve_label_alias = lambda label: label
        engine._type_token_index = {}
        engine.llm_client = MagicMock()
        engine.debug_plan = False
        engine.debug_kg_selection = False
        engine.strict_mode = False
        engine._debug_trace = {"raw_plan": [], "normalized_plan": [], "kg_selections": []}

        reasoning_input = ReasoningInput(
            scene_graph={
                "scene": {"description": "hand holding american flag"},
                "objects": [
                    {
                        "id": 1,
                        "bbox": [494, 0, 741, 162],
                        "label": "flag_united_states",
                        "class_name": "flag_united_states",
                        "detector_backend": "clip_flag_detector",
                        "detector_label": "United States Flag",
                        "confidence": 0.78,
                        "quality_flags": [],
                        "semantic_type": "icon",
                        "caption": "flag of the united states of america",
                    },
                ],
                "text": {"regions": []},
                "visual_regions": [],
                "layout": {"structure": "visual region grid", "image_type": "social_media"},
                "quality_summary": {"flag_count": 1},
                "infographic_analysis": {"mode": "standard"},
            },
            target_culture="India",
        )

        result = engine.analyze_image(reasoning_input)

        assert mock_kg_first.call_count == 0, "KG reasoning should not be called for flag objects"
        assert mock_llm_first.call_count == 0, "LLM reasoning should not be called for flag objects"

        flag_transforms = [
            t for t in result.transformations if t.original_type == "FLAG"
        ]
        assert len(flag_transforms) == 1
        assert flag_transforms[0].target_object == "India Flag"
        assert "United States Flag" in flag_transforms[0].rationale


@pytest.fixture
def project_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[2]


def test_find_approved_mapping_burger_street_food(project_root):
    from src.reasoning.knowledge_loader import KnowledgeLoader

    kg_path = project_root / "data" / "knowledge_base" / "countries_graph.json"
    if not kg_path.is_file():
        pytest.skip("countries_graph.json not generated")
    loader = KnowledgeLoader(str(kg_path))
    approved = loader.find_approved_mapping(
        "burger",
        "India",
        scene_context="street food ad",
        obj_type="FOOD",
    )
    assert approved is not None
    assert approved.get("target_element") == "Vada Pav"
    assert approved.get("auto_apply") is True


def test_filter_candidates_removes_meal_component_for_handheld_burger(project_root):
    from src.reasoning.knowledge_loader import KnowledgeLoader

    kg_path = project_root / "data" / "knowledge_base" / "countries_graph.json"
    if not kg_path.is_file():
        pytest.skip("countries_graph.json not generated")
    loader = KnowledgeLoader(str(kg_path))
    source_props = loader.infer_source_properties("burger", "FOOD", scene_context="street food")
    filtered = loader.filter_candidates_by_properties(
        ["Vada Pav", "Chapati", "Samosa"],
        source_props,
        "India",
        scene_context="street food",
    )
    assert "Chapati" not in filtered
    assert "Vada Pav" in filtered


def test_rank_candidates_hybrid_prefers_property_fit(project_root):
    from src.reasoning.knowledge_loader import KnowledgeLoader

    kg_path = project_root / "data" / "knowledge_base" / "countries_graph.json"
    if not kg_path.is_file():
        pytest.skip("countries_graph.json not generated")
    loader = KnowledgeLoader(str(kg_path))
    source_props = loader.infer_source_properties("burger", "FOOD", scene_context="street food")
    ranked = loader.rank_candidates_hybrid(
        "burger handheld street food",
        ["Chapati", "Vada Pav", "Thali Plate"],
        source_props,
        "India",
        scene_context="street food",
    )
    assert ranked
    assert ranked[0] == "Vada Pav"
