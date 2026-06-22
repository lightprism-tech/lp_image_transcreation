"""
KG-first reasoning configuration: tokens, type cues, flag rules, and prompt fragments.

YAML policy remains the fallback when mappings or graph knowledge omit a field.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from src.reasoning.policy_config import get_policy_bool, get_policy_dict, get_policy_list
from src.reasoning.prompt_config import get_prompt, get_prompt_list, require_prompt

if TYPE_CHECKING:
    from src.reasoning.knowledge_loader import KnowledgeLoader

logger = logging.getLogger(__name__)


def _normalize_key(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _tokenize_label(label: str) -> List[str]:
    text = _normalize_key(label).replace("-", " ")
    return [t for t in re.findall(r"[a-z0-9]+", text) if t]


def _use_kg_heuristics() -> bool:
    try:
        return get_policy_bool("use_kg_heuristic_tokens")
    except KeyError:
        return True


def get_reasoning_knowledge_block(kg_loader: KnowledgeLoader) -> Dict[str, Any]:
    block = getattr(kg_loader, "_reasoning_knowledge", None)
    return dict(block) if isinstance(block, dict) else {}


def get_scene_relations(kg_loader: KnowledgeLoader) -> Dict[str, Any]:
    rk = get_reasoning_knowledge_block(kg_loader)
    relations = rk.get("scene_relations")
    return dict(relations) if isinstance(relations, dict) else {}


def get_approved_mapping_rules(kg_loader: KnowledgeLoader) -> Dict[str, Any]:
    rk = get_reasoning_knowledge_block(kg_loader)
    rules = rk.get("approved_mapping_rules")
    return dict(rules) if isinstance(rules, dict) else {}


def get_reasoning_defaults(kg_loader: KnowledgeLoader) -> Dict[str, Any]:
    rk = get_reasoning_knowledge_block(kg_loader)
    defaults = rk.get("defaults")
    return dict(defaults) if isinstance(defaults, dict) else {}


def get_reasoning_default(
    kg_loader: KnowledgeLoader,
    key: str,
    *,
    policy_key: Optional[str] = None,
) -> str:
    """Resolve a reasoning default from KB first, then reasoning.yaml policy."""
    defaults = get_reasoning_defaults(kg_loader)
    value = defaults.get(key)
    if value is not None and str(value).strip():
        return str(value).strip()
    rk = get_reasoning_knowledge_block(kg_loader)
    if key == "western_context_token":
        top_level = rk.get("western_context_token")
        if top_level is not None and str(top_level).strip():
            return str(top_level).strip()
    if policy_key:
        try:
            from src.reasoning.policy_config import get_policy

            policy_value = get_policy(policy_key)
            if policy_value is not None and str(policy_value).strip():
                return str(policy_value).strip()
        except KeyError:
            pass
    return ""


def _scene_text_bundle(scene_graph: Dict[str, Any]) -> str:
    scene = scene_graph.get("scene") if isinstance(scene_graph.get("scene"), dict) else {}
    parts = [
        str(scene.get("description") or ""),
        str(scene.get("setting") or ""),
        str(scene.get("activity") or ""),
        str(scene.get("mood") or ""),
    ]
    visual = scene.get("visual_context") if isinstance(scene.get("visual_context"), dict) else {}
    parts.append(str(visual.get("prompt_context") or ""))
    return _normalize_key(" ".join(parts))


def collect_type_tokens(kg_loader: KnowledgeLoader, node_types: Set[str]) -> Set[str]:
    """Tokens from label_to_type entries whose type is in node_types."""
    types_upper = {str(t).strip().upper() for t in node_types if str(t).strip()}
    tokens: Set[str] = set()
    for label, node_type in (kg_loader.get_label_to_type() or {}).items():
        if str(node_type or "").strip().upper() not in types_upper:
            continue
        tokens.update(_tokenize_label(label))
        label_key = _normalize_key(label)
        if " " in label_key:
            tokens.add(label_key)
    rk = get_reasoning_knowledge_block(kg_loader)
    explicit = rk.get("scene_context_tokens")
    if isinstance(explicit, dict):
        for type_key, token_list in explicit.items():
            if str(type_key).strip().upper() not in types_upper:
                continue
            if isinstance(token_list, list):
                tokens.update(str(t).strip().lower() for t in token_list if str(t).strip())
    return tokens


def _object_label_text(obj: Dict[str, Any]) -> str:
    return " ".join(
        str(obj.get(field) or "")
        for field in ("label", "class_name", "original_class_name", "caption", "detector_label")
    )


def clip_flag_detector_backend() -> str:
    try:
        from src.reasoning.policy_config import get_policy

        return str(get_policy("clip_flag_detector_backend")).strip().lower()
    except KeyError:
        return "clip_flag_detector"


def is_clip_flag_detector_object(obj: Dict[str, Any]) -> bool:
    return str(obj.get("detector_backend") or "").lower() == clip_flag_detector_backend()


def is_flag_object_dict(obj: Dict[str, Any], kg_loader: Optional["KnowledgeLoader"] = None) -> bool:
    if is_clip_flag_detector_object(obj):
        return True
    label_key = _normalize_key(str(obj.get("class_name") or obj.get("label") or ""))
    if kg_loader is not None and label_key:
        mapped = str((kg_loader.get_label_to_type() or {}).get(label_key) or "").strip().upper()
        if mapped == "FLAG":
            return True
    return "flag" in _object_label_text(obj).lower()


def is_flag_edit_context(
    *,
    object_type: str = "",
    new_label: str = "",
    source_label: str = "",
    detector_label: str = "",
    detector_backend: str = "",
    kg_loader: Optional["KnowledgeLoader"] = None,
) -> bool:
    """True when Stage-3 should use flag-specific inpaint instructions."""
    if str(object_type or "").strip().upper() == "FLAG":
        return True
    obj = {
        "label": new_label or source_label or detector_label,
        "class_name": source_label or detector_label,
        "detector_label": detector_label or source_label,
        "detector_backend": detector_backend,
    }
    return is_flag_object_dict(obj, kg_loader)


def is_flag_dominant_scene(scene_graph: Dict[str, Any], kg_loader: KnowledgeLoader) -> bool:
    """
    True when the image is primarily a flag photo (KB scene_relations.flag_dominant rules).
    """
    relations = get_scene_relations(kg_loader).get("flag_dominant")
    if not isinstance(relations, dict) or not relations:
        return False

    objects = scene_graph.get("objects") if isinstance(scene_graph.get("objects"), list) else []
    clip_flags = sum(
        1
        for obj in objects
        if isinstance(obj, dict) and is_clip_flag_detector_object(obj)
    )
    quality = scene_graph.get("quality_summary") if isinstance(scene_graph.get("quality_summary"), dict) else {}
    flag_count = max(clip_flags, int(quality.get("flag_count", 0) or 0))
    min_flags = int(relations.get("min_clip_flag_count", 1))
    if flag_count < min_flags:
        return False

    scene_tokens = collect_type_tokens(kg_loader, {"FLAG"})
    scene_tokens.update(
        str(t).strip().lower()
        for t in (relations.get("scene_tokens") or [])
        if str(t).strip()
    )
    min_overlap = int(relations.get("min_scene_token_overlap", 1))
    scene_text = _scene_text_bundle(scene_graph)
    hits = sum(1 for token in scene_tokens if token and token in scene_text)
    return hits >= min_overlap


def should_preserve_in_flag_dominant_scene(
    obj: Dict[str, Any],
    scene_graph: Dict[str, Any],
    kg_loader: KnowledgeLoader,
) -> Tuple[bool, str]:
    """Preserve non-flag body/arm regions when KB marks the scene as flag-dominant."""
    if not is_flag_dominant_scene(scene_graph, kg_loader):
        return False, ""
    if is_flag_object_dict(obj, kg_loader):
        return False, ""

    relations = get_scene_relations(kg_loader).get("flag_dominant") or {}
    rules = relations.get("preserve_rules") if isinstance(relations.get("preserve_rules"), dict) else {}
    rationale = str(
        relations.get("preserve_non_flag_rationale")
        or get_reasoning_default(kg_loader, "preserve_non_flag_rationale")
    )

    backend = str(obj.get("detector_backend") or "").lower()
    preserve_backends = {
        str(v).strip().lower()
        for v in (rules.get("preserve_detector_backends") or [])
        if str(v).strip()
    }
    if backend and backend in preserve_backends:
        return True, rationale

    quality_flags = {str(f).strip().lower() for f in (obj.get("quality_flags") or [])}
    for flag in rules.get("preserve_quality_flags") or []:
        if str(flag).strip().lower() in quality_flags:
            return True, rationale

    label_tokens = set(_tokenize_label(_object_label_text(obj)))
    noise_tokens = {
        str(t).strip().lower()
        for t in (rules.get("caption_noise_tokens") or [])
        if str(t).strip()
    }
    compound = kg_loader.get_compound_label_config() if kg_loader else {}
    noise_tokens.update(
        str(t).strip().lower()
        for t in (compound.get("symbol_noise_tokens") or [])
        if str(t).strip()
    )
    if noise_tokens.intersection(label_tokens):
        return True, rationale

    inferred_type = str(
        (kg_loader.get_label_to_type() or {}).get(_normalize_key(obj.get("class_name") or obj.get("label") or ""))
        or ""
    ).upper()
    preserve_types = {
        str(t).strip().upper()
        for t in (rules.get("preserve_inferred_types") or [])
        if str(t).strip()
    }
    if inferred_type and inferred_type in preserve_types:
        return True, rationale

    person_tokens = {
        str(t).strip().lower()
        for t in (compound.get("person_signal_tokens") or [])
        if str(t).strip()
    }
    preserve_body_tokens = {
        str(t).strip().lower()
        for t in (rules.get("preserve_body_tokens") or [])
        if str(t).strip()
    }
    if person_tokens.intersection(label_tokens) and preserve_body_tokens.intersection(label_tokens):
        return True, rationale

    detector_label = _normalize_key(str(obj.get("detector_label") or ""))
    preserve_detector_labels = {
        str(v).strip().lower()
        for v in (rules.get("preserve_detector_labels") or [])
        if str(v).strip()
    }
    if detector_label in preserve_detector_labels:
        return True, rationale

    return False, ""


def _bbox_area(bbox: List[int]) -> int:
    if not bbox or len(bbox) < 4:
        return 0
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _score_flag_transform(
    transform: Any,
    obj: Dict[str, Any],
    scene_graph: Dict[str, Any],
    selection: Dict[str, Any],
) -> float:
    from src.reasoning.edit_region_meta import infer_scene_canvas_size

    score = float(obj.get("confidence", 0.0) or 0.0)
    if is_clip_flag_detector_object(obj):
        score += float(selection.get("clip_flag_detector_bonus", 500.0))

    bbox = transform.bbox if hasattr(transform, "bbox") else None
    if not isinstance(bbox, list) or len(bbox) < 4:
        bbox = obj.get("bbox") if isinstance(obj.get("bbox"), list) else []
    area = _bbox_area(bbox)
    score += area * float(selection.get("area_weight", 0.01))

    canvas_w, canvas_h = infer_scene_canvas_size(scene_graph)
    canvas_area = max(1, int(canvas_w) * int(canvas_h))
    area_ratio = area / canvas_area
    skip_below = float(selection.get("skip_area_ratio_below", 0.03))
    if area_ratio < skip_below:
        score -= float(selection.get("small_region_penalty", 400.0))

    placement = str(getattr(transform, "placement", "") or "").lower()
    prefer_placements = {
        str(v).strip().lower()
        for v in (selection.get("prefer_placement_keywords") or [])
        if str(v).strip()
    }
    if any(keyword in placement for keyword in prefer_placements):
        score += float(selection.get("placement_bonus", 120.0))

    bottom_penalty = float(selection.get("bottom_band_penalty", 250.0))
    if bbox and len(bbox) >= 4 and canvas_h > 0:
        center_y = (bbox[1] + bbox[3]) / 2.0
        if center_y >= canvas_h * float(selection.get("bottom_band_ratio", 0.72)):
            score -= bottom_penalty

    return score


def coordinate_flag_scene_transformations(
    transformations: List[Any],
    preservations: List[Any],
    scene_objects: List[Dict[str, Any]],
    scene_graph: Dict[str, Any],
    kg_loader: KnowledgeLoader,
) -> Tuple[List[Any], List[Any]]:
    """
    In flag-dominant scenes: drop non-flag transforms and keep at most N flag edits (KB).
    """
    if not is_flag_dominant_scene(scene_graph, kg_loader):
        return transformations, preservations

    relations = get_scene_relations(kg_loader).get("flag_dominant") or {}
    selection = relations.get("flag_edit_selection") if isinstance(relations.get("flag_edit_selection"), dict) else {}
    max_flags = int(selection.get("max_flag_transforms", 1))
    demote_rationale = str(
        relations.get("demote_extra_flag_rationale")
        or get_reasoning_default(kg_loader, "demote_extra_flag_rationale")
    )

    objects_by_id: Dict[Any, Dict[str, Any]] = {}
    for obj in scene_objects:
        if isinstance(obj, dict) and obj.get("id") is not None:
            objects_by_id[obj.get("id")] = obj

    from src.reasoning.schemas import Preservation

    preserve_non_flag_rationale = str(
        relations.get("preserve_non_flag_rationale")
        or get_reasoning_default(kg_loader, "preserve_non_flag_transform_rationale")
    )
    flag_transforms: List[Any] = []
    updated_preservations = list(preservations)

    for item in transformations:
        if str(getattr(item, "original_type", "") or "").upper() == "FLAG":
            flag_transforms.append(item)
            continue
        updated_preservations.append(
            Preservation(
                original_object=item.original_object,
                rationale=preserve_non_flag_rationale,
            )
        )

    if len(flag_transforms) <= max_flags:
        return flag_transforms, updated_preservations

    scored: List[Tuple[float, Any]] = []
    for transform in flag_transforms:
        obj = objects_by_id.get(getattr(transform, "object_id", None), {})
        scored.append((_score_flag_transform(transform, obj, scene_graph, selection), transform))
    scored.sort(key=lambda row: row[0], reverse=True)

    kept = [scored[0][1]]
    for _, extra in scored[1:]:
        updated_preservations.append(
            Preservation(
                original_object=extra.original_object,
                rationale=demote_rationale,
            )
        )
    logger.info(
        "Flag-dominant scene: kept %d/%d flag transforms (max=%d)",
        len(kept),
        len(flag_transforms),
        max_flags,
    )
    return kept, updated_preservations


def build_type_label_cues(kg_loader: KnowledgeLoader) -> Dict[str, str]:
    """
    Type cues for label/caption token matching: explicit KG cues, then label_to_type tokens,
    then policy YAML fallback.
    """
    cues: Dict[str, str] = {}
    explicit_locked: Set[str] = set()
    if _use_kg_heuristics():
        rk = get_reasoning_knowledge_block(kg_loader)
        explicit = rk.get("type_label_cues")
        if isinstance(explicit, dict):
            for cue, node_type in explicit.items():
                cue_text = str(cue or "").strip().lower()
                type_text = str(node_type or "").strip().upper()
                if cue_text and type_text:
                    cues[cue_text] = type_text
                    explicit_locked.add(cue_text)
                    for token in _tokenize_label(cue_text):
                        if token:
                            explicit_locked.add(token)

        label_to_type = kg_loader.get_label_to_type() or {}
        stopwords = {
            str(t).strip().lower()
            for t in get_policy_list("type_inference_stopwords")
            if str(t).strip()
        }
        for label, node_type in label_to_type.items():
            type_text = str(node_type or "").strip().upper()
            if not type_text:
                continue
            label_key = _normalize_key(label)
            if " " in label_key and label_key not in cues:
                cues[label_key] = type_text
            for token in _tokenize_label(label):
                if len(token) < 3 or token in stopwords or token in explicit_locked:
                    continue
                existing = cues.get(token)
                if not existing or len(token) > len(existing):
                    cues[token] = type_text

    if cues:
        return cues

    if not _use_kg_heuristics():
        try:
            return get_policy_dict("type_label_cues")
        except (KeyError, TypeError):
            return {}
    return {}


def collect_heuristic_tokens(
    kg_loader: KnowledgeLoader,
    category: str,
    target_culture: str = "",
) -> Set[str]:
    """
    Collect heuristic tokens for scene_override, infographic_cultural_cues, or placeholder_text.
    """
    category_key = str(category or "").strip().lower()
    culture_lower = _normalize_key(target_culture)
    tokens: Set[str] = set()

    if _use_kg_heuristics():
        rk = get_reasoning_knowledge_block(kg_loader)
        prompt_tokens = rk.get("prompt_tokens")
        if isinstance(prompt_tokens, dict):
            raw = prompt_tokens.get(category_key)
            if isinstance(raw, list):
                tokens.update(str(t).strip().lower() for t in raw if str(t).strip())

        if category_key == "scene_override":
            tokens.update(_tokens_from_substitution_rules(kg_loader, culture_lower, source_types={"FOOD"}))
            tokens.update(_tokens_from_scene_rules(kg_loader, culture_lower))
            western = get_reasoning_default(
                kg_loader,
                "western_context_token",
                policy_key="western_context_token",
            )
            if western:
                tokens.add(western.lower())

        if category_key == "infographic_cultural_cues":
            source_token_getter = getattr(kg_loader, "get_cross_culture_source_tokens", None)
            if callable(source_token_getter):
                tokens.update(source_token_getter())
            tokens.update(
                _tokens_from_substitution_rules(
                    kg_loader,
                    culture_lower,
                    source_types={"CLOTHING", "FOOD", "SYMBOL"},
                )
            )

    if tokens:
        return tokens

    yaml_key = {
        "scene_override": "tokens.scene_override",
        "infographic_cultural_cues": "tokens.infographic_cultural_cues",
        "placeholder_text": "tokens.placeholder_text",
    }.get(category_key, f"tokens.{category_key}")
    return {str(t).strip().lower() for t in get_prompt_list(yaml_key) if str(t).strip()}


def _tokens_from_substitution_rules(
    kg_loader: KnowledgeLoader,
    target_culture: str,
    source_types: Optional[Set[str]] = None,
) -> Set[str]:
    tokens: Set[str] = set()
    rules = getattr(kg_loader, "_substitution_rules", None) or []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        rule_culture = _normalize_key(
            str(rule.get("target_culture") or rule.get("target_country") or "")
        )
        if target_culture and rule_culture and rule_culture != target_culture:
            continue
        rule_type = str(rule.get("source_type") or "").strip().upper()
        if source_types and rule_type not in source_types:
            continue
        for token in rule.get("source_tokens") or []:
            text = str(token).strip().lower()
            if text:
                tokens.add(text)
    return tokens


def _tokens_from_scene_rules(kg_loader: KnowledgeLoader, target_culture: str) -> Set[str]:
    tokens: Set[str] = set()
    scene_inf = getattr(kg_loader, "_scene_inference", None) or {}
    for rule in scene_inf.get("scene_token_rules") or []:
        if not isinstance(rule, dict):
            continue
        rule_culture = _normalize_key(str(rule.get("target_culture") or ""))
        if target_culture and rule_culture and rule_culture != target_culture:
            continue
        for token in rule.get("source_tokens") or []:
            text = str(token).strip().lower()
            if text:
                tokens.add(text)
    return tokens


def resolve_flag_scene_adaptation(
    kg_loader: KnowledgeLoader,
    target_culture: str,
    transformations: List[Any],
    scene_graph: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    When the plan is flag-only (or KB marks a flag-dominant scene), use flag scene hints
    instead of wedding/architecture scene candidates (e.g. Mandap on a waving-flag photo).
    """
    if not transformations:
        return None
    flag_only = all(
        str(getattr(item, "original_type", None) or "").upper() == "FLAG"
        for item in transformations
    )
    if not flag_only:
        if not scene_graph or not is_flag_dominant_scene(scene_graph, kg_loader):
            return None

    rk = get_reasoning_knowledge_block(kg_loader)
    flag_cfg = rk.get("flag_substitution") if isinstance(rk.get("flag_substitution"), dict) else {}
    scene_cfg = flag_cfg.get("scene_adaptation")
    if not isinstance(scene_cfg, dict) or not scene_cfg:
        return None

    scene_template = str(scene_cfg.get("scene") or "").strip()
    if not scene_template:
        scene_template = get_reasoning_default(kg_loader, "flag_scene_display_template") or "{target_culture} flag display"
    lighting = str(scene_cfg.get("lighting") or get_reasoning_default(kg_loader, "flag_scene_lighting"))
    style = str(scene_cfg.get("style") or get_reasoning_default(kg_loader, "flag_scene_style"))
    return {
        "scene": scene_template.format(target_culture=target_culture),
        "elements": [
            str(value).format(target_culture=target_culture)
            for value in (scene_cfg.get("elements") or [])
            if str(value).strip()
        ],
        "lighting": lighting,
        "style": style,
    }


def resolve_target_flag_label(kg_loader: KnowledgeLoader, target_culture: str) -> str:
    """Resolve the target-culture flag label from KB template and catalog nodes."""
    rk = get_reasoning_knowledge_block(kg_loader)
    flag_cfg = rk.get("flag_substitution") if isinstance(rk.get("flag_substitution"), dict) else {}
    target_template = str(
        flag_cfg.get("target_label_template")
        or get_reasoning_default(
            kg_loader,
            "flag_target_label_template",
            policy_key="flag_target_label_template",
        )
        or "{target_culture} Flag"
    ).strip()
    template_label = target_template.format(target_culture=target_culture)

    catalog_labels: List[str] = []
    try:
        nodes = kg_loader.get_nodes_by_type_and_culture("FLAG", target_culture)
        catalog_labels = [
            str(getattr(node, "label", "") or "").strip()
            for node in nodes
            if str(getattr(node, "label", "") or "").strip()
        ]
    except Exception:
        catalog_labels = []

    norm_template = _normalize_key(template_label)
    for label in catalog_labels:
        if _normalize_key(label) == norm_template:
            return label
    for label in catalog_labels:
        if "flag" in _normalize_key(label):
            return label

    found = kg_loader.find_node(template_label)
    if found is not None and str(getattr(found, "label", "") or "").strip():
        return str(found.label)

    overrides = flag_cfg.get("target_label_overrides")
    if isinstance(overrides, list):
        culture_norm = _normalize_key(target_culture)
        for entry in overrides:
            if not isinstance(entry, dict):
                continue
            entry_culture = _normalize_key(str(entry.get("target_culture") or ""))
            if entry_culture and entry_culture != culture_norm:
                continue
            override_label = str(entry.get("target_label") or "").strip()
            if override_label:
                return override_label

    return template_label


def resolve_flag_substitution(
    kg_loader: KnowledgeLoader,
    source_flag_label: str,
    target_culture: str,
) -> Optional[Dict[str, Any]]:
    """
    Resolve flag-to-flag substitution from reasoning_knowledge.flag_substitution or catalog.
    """
    rk = get_reasoning_knowledge_block(kg_loader)
    flag_cfg = rk.get("flag_substitution") if isinstance(rk.get("flag_substitution"), dict) else {}

    target_label = resolve_target_flag_label(kg_loader, target_culture)
    confidence = float(flag_cfg.get("confidence", 0.95))
    rationale_template = str(
        flag_cfg.get("rationale_template")
        or get_reasoning_default(
            kg_loader,
            "flag_substitution_rationale_template",
            policy_key="flag_substitution_rationale_template",
        )
    ).strip()

    label_attrs = kg_loader.get_visual_attributes(
        label=target_label,
        obj_type="FLAG",
        culture_name=target_culture,
    )
    visual_cfg = flag_cfg.get("visual_attributes")
    if isinstance(label_attrs, dict) and all(str(label_attrs.get(k) or "").strip() for k in ("shape", "color", "texture", "context")):
        visual_attributes = label_attrs
    elif isinstance(visual_cfg, dict) and visual_cfg:
        visual_attributes = {
            str(k): str(v).format(target_culture=target_culture)
            for k, v in visual_cfg.items()
        }
    else:
        defaults = get_reasoning_defaults(kg_loader).get("flag_visual_attributes")
        if isinstance(defaults, dict) and defaults:
            context_template = str(defaults.get("context_template") or "{target_culture} national flag")
            visual_attributes = {
                "shape": str(defaults.get("shape") or "").strip(),
                "color": str(defaults.get("color") or "").strip(),
                "texture": str(defaults.get("texture") or "").strip(),
                "context": context_template.format(target_culture=target_culture),
            }
        else:
            visual_attributes = {
                "shape": "",
                "color": "",
                "texture": "",
                "context": "",
            }

    canonical_target = target_label
    resolve_alias = getattr(kg_loader, "resolve_label_alias", None)
    if callable(resolve_alias):
        canonical_target = resolve_alias(target_label) or target_label

    return {
        "target_object": target_label,
        "canonical_target_object": canonical_target,
        "confidence": confidence,
        "rationale": rationale_template.format(
            source_flag=source_flag_label,
            target_flag=canonical_target,
            target_culture=target_culture,
        ),
        "visual_attributes": visual_attributes,
        "original_type": "FLAG",
    }


def get_prompt_fragment(name: str, **kwargs: Any) -> str:
    """Load a prompt fragment from reasoning.yaml."""
    kwargs.pop("default", None)
    template = require_prompt(f"fragments.{name}")
    if kwargs:
        return template.format(**kwargs)
    return template


def build_candidate_instruction(
    candidates: List[str],
    obj_type: str,
    has_candidates: bool,
) -> str:
    if has_candidates and candidates:
        return get_prompt_fragment(
            "kg_first_with_candidates",
            candidates=candidates,
            obj_type=obj_type,
        )
    return get_prompt_fragment("kg_first_no_candidates")


def build_human_region_block(is_person_region: bool) -> str:
    if not is_person_region:
        return ""
    return get_prompt_fragment("human_region_policy")


def get_flag_substitution_settings(kg_loader: Optional["KnowledgeLoader"] = None) -> Dict[str, Any]:
    """Merge KG flag_substitution block with reasoning.yaml policy fallbacks."""
    flag_cfg: Dict[str, Any] = {}
    if kg_loader is not None:
        rk = get_reasoning_knowledge_block(kg_loader)
        raw = rk.get("flag_substitution")
        if isinstance(raw, dict):
            flag_cfg = raw
    merge_policy = get_policy_dict("flag_object_merge")
    transform_policy = get_policy_dict("flag_transform")
    return {
        "merge_gap_px": int(flag_cfg.get("merge_gap_px") or merge_policy.get("gap_px") or 12),
        "merge_min_iou": float(flag_cfg.get("merge_min_iou") or merge_policy.get("min_iou") or 0.15),
        "max_merged_area_ratio": float(
            flag_cfg.get("max_merged_area_ratio") or merge_policy.get("max_area_ratio") or 0.25
        ),
        "min_actionable_area_ratio": float(
            flag_cfg.get("min_actionable_area_ratio")
            or transform_policy.get("min_actionable_area_ratio")
            or 0.012
        ),
    }


def is_actionable_flag_object(
    obj: Dict[str, Any],
    scene_graph: Dict[str, Any],
    kg_loader: KnowledgeLoader,
) -> bool:
    """Skip tiny or degenerate flag tiles that produce patch artifacts in Stage 3."""
    from src.reasoning.edit_region_meta import infer_scene_canvas_size, resolve_effective_edit_bbox

    bbox = resolve_effective_edit_bbox(obj)
    if not bbox:
        return False
    canvas_w, canvas_h = infer_scene_canvas_size(scene_graph)
    canvas_area = max(1, int(canvas_w) * int(canvas_h))
    bbox_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    min_ratio = get_flag_substitution_settings(kg_loader)["min_actionable_area_ratio"]
    return (bbox_area / canvas_area) >= min_ratio
