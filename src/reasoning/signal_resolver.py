"""
Dynamic object-signal resolution for Stage 2 reasoning.

Uses perception outputs (detector label, caption, attributes, quality flags) and the
KB type vocabulary index — not per-image hardcoded maps — to infer editable types,
allowed substitutes, and substitution fitness.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from src.reasoning.knowledge_loader import KnowledgeLoader
from src.reasoning.policy_config import (
    get_policy,
    get_policy_dict,
    get_policy_float,
    get_policy_int,
    get_policy_list,
    get_policy_set,
)

logger = logging.getLogger(__name__)

def _perception_settings_path() -> Path:
    rel = str(get_policy("perception_settings_path")).strip()
    project_root = Path(__file__).resolve().parents[2]
    return project_root / rel
_PERSON_LABEL_CACHE: Optional[Set[str]] = None


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _normalize_text(value).lower()).strip()


def _tokenize_label(value: Any) -> List[str]:
    return [t for t in _normalize_key(value).split() if t]


def _type_inference_stopwords() -> Set[str]:
    return {str(t).strip().lower() for t in get_policy_list("type_inference_stopwords") if str(t).strip()}


def _filter_type_tokens(tokens: Set[str]) -> Set[str]:
    stopwords = _type_inference_stopwords()
    min_len = get_policy_int("min_signal_token_length")
    return {t for t in tokens if t and t not in stopwords and len(t) > min_len}


def _scope_excluded_types() -> Set[str]:
    return get_policy_set("scope_excluded_types")


def load_person_detector_labels() -> Set[str]:
    """Person classes from perception config (YOLO/ViT/fallback lists), cached."""
    global _PERSON_LABEL_CACHE
    if _PERSON_LABEL_CACHE is not None:
        return set(_PERSON_LABEL_CACHE)

    labels: Set[str] = set()
    policy_labels = get_policy_list("detector_person_labels")
    labels.update(_normalize_key(v) for v in policy_labels if _normalize_key(v))

    perception_settings = _perception_settings_path()
    if perception_settings.is_file():
        try:
            with open(perception_settings, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            pipeline = (data.get("pipeline") or {})
            for item in pipeline.get("fallback_actionable_classes") or []:
                key = _normalize_key(item)
                if key == "person":
                    labels.add(key)
            vit = ((data.get("detectors") or {}).get("vit") or {})
            for item in vit.get("labels") or []:
                key = _normalize_key(item)
                if key == "person":
                    labels.add(key)
        except (OSError, yaml.YAMLError) as exc:
            logger.debug("Could not load perception person labels: %s", exc)

    if not labels:
        labels.add("person")
    _PERSON_LABEL_CACHE = labels
    return set(labels)


@dataclass
class ObjectEditContext:
    """Resolved constraints for one localized object edit."""

    obj_type: str
    source_culture: str
    allowed_target_types: Set[str] = field(default_factory=set)
    primary_signal_tokens: Set[str] = field(default_factory=set)
    is_person_region: bool = False
    caption_authoritative: bool = False
    type_scores: Dict[str, int] = field(default_factory=dict)


def _caption_authoritative(obj: Dict[str, Any]) -> bool:
    flags = {str(f).strip().lower() for f in (obj.get("quality_flags") or [])}
    if "detector_caption_mismatch" in flags or "uncertain_label" in flags:
        return True
    fused = float(obj.get("fused_confidence", obj.get("confidence", 0.0)) or 0.0)
    min_fused = get_policy_float("caption_authoritative_max_fused_confidence")
    return fused > 0 and fused < min_fused


def _token_sets_for_object(
    obj: Dict[str, Any],
    source_label: str,
    *,
    caption_authoritative: bool,
    is_person_region: bool,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Return (caption_tokens, label_tokens, primary_tokens)."""
    caption = _normalize_text(obj.get("caption"))
    caption_tokens = _filter_type_tokens(set(_tokenize_label(caption)))

    label_parts: List[str] = []
    for field_name in ("label", "class_name", "original_class_name", "detector_label"):
        value = _normalize_text(obj.get(field_name))
        if value:
            label_parts.append(value)
    if source_label:
        label_parts.append(source_label)
    label_tokens = _filter_type_tokens(set(_tokenize_label(" ".join(label_parts))))

    if is_person_region:
        attrs = obj.get("attributes") or {}
        clothing = attrs.get("clothing")
        if isinstance(clothing, list):
            for item in clothing:
                if str(item).strip():
                    label_tokens.update(_filter_type_tokens(set(_tokenize_label(str(item)))))
        elif isinstance(clothing, str) and clothing.strip():
            label_tokens.update(_filter_type_tokens(set(_tokenize_label(clothing))))

    if caption_authoritative:
        primary = set(caption_tokens)
        if not primary:
            primary = set(label_tokens)
    else:
        primary = set(label_tokens)
        if caption_tokens:
            primary = primary.union(caption_tokens)

    return caption_tokens, label_tokens, primary


def _refine_primary_tokens_for_person(
    primary_tokens: Set[str],
    caption_tokens: Set[str],
    label_tokens: Set[str],
    type_token_index: Dict[str, Set[str]],
) -> Set[str]:
    """Drop scene-bleed caption tokens for person regions using KB CLOTHING vocabulary."""
    clothing_vocab = _filter_type_tokens(type_token_index.get("CLOTHING") or set())
    if clothing_vocab:
        refined = (primary_tokens.intersection(clothing_vocab)) | label_tokens
        if refined:
            return _filter_type_tokens(refined)
    return primary_tokens


def _is_person_region(obj: Dict[str, Any]) -> bool:
    detector = _normalize_key(obj.get("detector_label"))
    if detector in load_person_detector_labels():
        return True

    attrs = obj.get("attributes") or {}
    gender = _normalize_key(attrs.get("gender"))
    pose = _normalize_key(attrs.get("pose"))
    age = _normalize_key(attrs.get("age"))
    clothing = attrs.get("clothing")
    has_clothing = (
        (isinstance(clothing, list) and any(str(c).strip() for c in clothing))
        or (isinstance(clothing, str) and bool(clothing.strip()))
    )
    if has_clothing:
        return True
    if gender and gender not in {"unknown", ""}:
        return True
    if pose and pose not in {"unknown", ""}:
        return True
    if age and age not in {"unknown", ""}:
        return True
    return False


def score_cultural_types(
    caption_tokens: Set[str],
    label_tokens: Set[str],
    type_token_index: Dict[str, Set[str]],
    *,
    caption_weight: int,
    label_weight: int,
    excluded_types: Optional[Set[str]] = None,
) -> Dict[str, int]:
    excluded = set(excluded_types or set()) | _scope_excluded_types()
    scores: Dict[str, int] = {}
    for node_type, hint_tokens in type_token_index.items():
        node_type_upper = str(node_type or "").upper()
        if node_type_upper in excluded or not hint_tokens:
            continue
        vocab = _filter_type_tokens(hint_tokens)
        cap_score = len(caption_tokens.intersection(vocab))
        lab_score = len(label_tokens.intersection(vocab))
        total = (cap_score * caption_weight) + (lab_score * label_weight)
        if total > 0:
            scores[node_type_upper] = total
    return scores


def _type_vocab_jaccard(
    type_a: str,
    type_b: str,
    type_token_index: Dict[str, Set[str]],
) -> float:
    vocab_a = _filter_type_tokens(type_token_index.get(type_a) or set())
    vocab_b = _filter_type_tokens(type_token_index.get(type_b) or set())
    if not vocab_a or not vocab_b:
        return 0.0
    union = vocab_a.union(vocab_b)
    if not union:
        return 0.0
    return len(vocab_a.intersection(vocab_b)) / len(union)


def _matrix_allowed_targets(source_type: str) -> Set[str]:
    raw = get_policy("transform_type_compatibility")
    if not isinstance(raw, dict):
        return set()
    source_key = str(source_type or "").strip().upper()
    allowed = raw.get(source_key) or raw.get(source_key.lower()) or []
    if isinstance(allowed, str):
        return {allowed.strip().upper()} if allowed.strip() else set()
    if isinstance(allowed, list):
        return {str(item).strip().upper() for item in allowed if str(item).strip()}
    return set()


def types_compatible_dynamic(
    source_type: str,
    target_type: str,
    type_token_index: Dict[str, Set[str]],
) -> bool:
    source_key = str(source_type or "").strip().upper() or "OBJECT"
    target_key = str(target_type or "").strip().upper()
    if not target_key:
        return False
    if source_key == target_key:
        return True

    matrix_allowed = _matrix_allowed_targets(source_key)
    if matrix_allowed and target_key in matrix_allowed:
        return True

    min_jaccard = get_policy_float("type_vocab_compat_min_jaccard")
    return _type_vocab_jaccard(source_key, target_key, type_token_index) >= min_jaccard


def _allowed_types_for_person(type_token_index: Dict[str, Set[str]]) -> Set[str]:
    available = {str(t).upper() for t in type_token_index.keys()}
    preferred = str(get_policy("person_region_target_type")).strip().upper()
    if preferred in available:
        return {preferred}
    if "CLOTHING" in available:
        return {"CLOTHING"}
    return set()


def expand_allowed_target_types(
    obj_type: str,
    type_token_index: Dict[str, Set[str]],
    is_person_region: bool,
) -> Set[str]:
    if is_person_region:
        return _allowed_types_for_person(type_token_index)

    obj_type_upper = str(obj_type or "").strip().upper() or "OBJECT"
    allowed = {obj_type_upper}
    min_jaccard = get_policy_float("type_vocab_compat_min_jaccard")
    for candidate_type in type_token_index.keys():
        candidate_upper = str(candidate_type or "").upper()
        if candidate_upper in _scope_excluded_types():
            continue
        if _type_vocab_jaccard(obj_type_upper, candidate_upper, type_token_index) >= min_jaccard:
            allowed.add(candidate_upper)
    return allowed


def resolve_object_edit_context(
    obj: Dict[str, Any],
    source_label: str,
    kg_loader: KnowledgeLoader,
    type_token_index: Dict[str, Set[str]],
) -> ObjectEditContext:
    """
    Infer object type and allowed substitute types from perception + KB vocabulary only.
    """
    label_to_type = kg_loader.get_label_to_type()
    caption_auth = _caption_authoritative(obj)
    person_region = _is_person_region(obj)

    cap_weight = get_policy_int("caption_type_weight_when_authoritative")
    lab_weight = get_policy_int("label_type_weight_when_authoritative")
    if not caption_auth:
        cap_weight = get_policy_int("caption_type_weight_default")
        lab_weight = get_policy_int("label_type_weight_default")

    caption_tokens, label_tokens, primary_tokens = _token_sets_for_object(
        obj,
        source_label,
        caption_authoritative=caption_auth,
        is_person_region=person_region,
    )
    if person_region:
        primary_tokens = _refine_primary_tokens_for_person(
            primary_tokens, caption_tokens, label_tokens, type_token_index
        )

    excluded_for_person = get_policy_set("human_subject_excluded_inference_types") if person_region else set()
    type_scores = score_cultural_types(
        caption_tokens,
        label_tokens,
        type_token_index,
        caption_weight=cap_weight,
        label_weight=lab_weight,
        excluded_types=excluded_for_person,
    )

    obj_type = str(get_policy("default_object_type"))
    if type_scores:
        obj_type = max(type_scores.items(), key=lambda item: item[1])[0]

    label_lower = _normalize_key(source_label)
    if label_lower in label_to_type:
        mapped = str(label_to_type[label_lower] or "").upper()
        if mapped and mapped not in _scope_excluded_types() and mapped not in excluded_for_person:
            if not type_scores or type_scores.get(mapped, 0) >= max(type_scores.values()) - 1:
                obj_type = mapped

    semantic_type = str(obj.get("semantic_type") or "").strip().lower()
    semantic_map = get_policy("semantic_type_fallbacks")
    if isinstance(semantic_map, dict):
        sem_fallback = str(semantic_map.get(semantic_type) or "").strip().upper()
        if sem_fallback and obj_type in {"object", ""}:
            obj_type = sem_fallback

    if person_region:
        default_person_type = str(get_policy("person_region_target_type")).strip().upper()
        obj_type = default_person_type if default_person_type else "CLOTHING"

    from src.reasoning.compound_label import infer_obj_type_override

    type_override = infer_obj_type_override(
        primary_tokens.union(label_tokens),
        is_person_region=person_region,
        current_type=obj_type,
        kg_loader=kg_loader,
    )
    if type_override:
        obj_type = type_override

    source_culture = str(get_policy("default_source_culture"))
    source_node = kg_loader.find_node(source_label)
    if source_node:
        node_type = str(source_node.type or "").upper()
        default_culture = str(get_policy("default_source_culture"))
        source_culture = kg_loader.get_culture_of_node(source_node.id) or default_culture
        if node_type not in _scope_excluded_types() and node_type not in excluded_for_person:
            if not type_scores or type_scores.get(node_type, 0) >= max(type_scores.values(), default=0):
                obj_type = node_type

    allowed_target_types = expand_allowed_target_types(
        obj_type, type_token_index, person_region
    )

    return ObjectEditContext(
        obj_type=obj_type,
        source_culture=source_culture,
        allowed_target_types=allowed_target_types,
        primary_signal_tokens=primary_tokens,
        is_person_region=person_region,
        caption_authoritative=caption_auth,
        type_scores=type_scores,
    )


def target_node_type(kg_loader: KnowledgeLoader, target_label: str) -> Optional[str]:
    node = kg_loader.find_node(target_label)
    if not node:
        return None
    return str(getattr(node, "type", None) or "").strip().upper() or None


def filter_candidates_for_context(
    candidates: List[str],
    context: ObjectEditContext,
    kg_loader: KnowledgeLoader,
    type_token_index: Dict[str, Set[str]],
) -> List[str]:
    if not candidates:
        return []
    filtered: List[str] = []
    for label in candidates:
        node_type = target_node_type(kg_loader, label) or ""
        if not node_type:
            # Keep KB-catalog names even when the graph node lookup is unavailable in tests.
            filtered.append(label)
            continue
        if node_type in context.allowed_target_types:
            filtered.append(label)
            continue
        if types_compatible_dynamic(context.obj_type, node_type, type_token_index):
            filtered.append(label)
    return filtered


def substitution_fitness(
    context: ObjectEditContext,
    target_label: str,
    kg_loader: KnowledgeLoader,
    type_token_index: Dict[str, Set[str]],
    *,
    caption_tokens: Optional[Set[str]] = None,
    catalog_candidates: Optional[List[str]] = None,
) -> float:
    """Score how well a target label fits local perception signals (0..1)."""
    target_tokens = _filter_type_tokens(set(_tokenize_label(target_label)))
    if not target_tokens:
        return 0.0

    signal = context.primary_signal_tokens
    overlap = len(signal.intersection(target_tokens))
    token_score = overlap / max(1, len(target_tokens))

    target_type = target_node_type(kg_loader, target_label) or ""
    if target_type == context.obj_type:
        type_score = 1.0
    elif types_compatible_dynamic(context.obj_type, target_type, type_token_index):
        type_score = get_policy_float("catalog_type_match_score_floor")
    else:
        type_score = 0.0

    caption_bonus = 0.0
    if context.caption_authoritative and caption_tokens:
        cap_overlap = len(caption_tokens.intersection(target_tokens))
        caption_bonus = min(1.0, cap_overlap / max(1, len(target_tokens)))

    token_weight = get_policy_float("fitness_token_weight")
    type_weight = get_policy_float("fitness_type_weight")
    caption_weight = get_policy_float("fitness_caption_bonus_weight")
    score = max(
        0.0,
        min(
            1.0,
            (token_weight * token_score)
            + (type_weight * type_score)
            + (caption_weight * caption_bonus),
        ),
    )
    catalog_keys = {_normalize_key(c) for c in (catalog_candidates or [])}
    if catalog_keys and _normalize_key(target_label) in catalog_keys:
        if not target_type or target_type == context.obj_type:
            score = max(score, get_policy_float("catalog_type_match_fitness_floor"))
    return score


def _rationale_target_overlap(rationale: str, target_label: str) -> int:
    rationale_tokens = _filter_type_tokens(set(_tokenize_label(rationale)))
    target_tokens = _filter_type_tokens(set(_tokenize_label(target_label)))
    return len(rationale_tokens.intersection(target_tokens))


def ground_target_from_rationale(
    rationale: str,
    candidates: List[str],
    kg_loader: KnowledgeLoader,
) -> Optional[str]:
    if not rationale or not candidates:
        return None
    min_overlap = get_policy_int("rationale_target_min_token_overlap")
    best_label = None
    best_score = 0
    rationale_tokens = _filter_type_tokens(set(_tokenize_label(rationale)))
    for candidate in candidates:
        candidate_tokens = _filter_type_tokens(set(_tokenize_label(candidate)))
        overlap = len(rationale_tokens.intersection(candidate_tokens))
        if overlap > best_score:
            best_score = overlap
            best_label = candidate
    if best_label and best_score >= min_overlap:
        return best_label
    for token in sorted(rationale_tokens, key=len, reverse=True):
        if len(token) < 3:
            continue
        node = kg_loader.find_node(token)
        if node and node.label in candidates:
            return node.label
    return None


def validate_reasoning_for_object(
    reasoning_result: Dict[str, Any],
    *,
    obj: Dict[str, Any],
    context: ObjectEditContext,
    source_label: str,
    candidate_labels: List[str],
    kg_loader: KnowledgeLoader,
    type_token_index: Dict[str, Set[str]],
) -> Dict[str, Any]:
    """Enforce signal fit, allowed types, and rationale alignment before plan emission."""
    result = dict(reasoning_result)
    action = _normalize_key(result.get("action"))
    if action != "transform":
        return result

    target = _normalize_text(result.get("target_object"))
    rationale = _normalize_text(result.get("rationale")) or ""
    ranked = filter_candidates_for_context(candidate_labels, context, kg_loader, type_token_index)

    caption_tokens, _, _ = _token_sets_for_object(
        obj,
        source_label,
        caption_authoritative=context.caption_authoritative,
        is_person_region=context.is_person_region,
    )

    if context.is_person_region and not ranked:
        result["action"] = "preserve"
        result["target_object"] = source_label
        result["rationale"] = (
            f"{rationale} Person-region policy: no type-compatible apparel candidates; preserved."
        ).strip()
        result["confidence"] = min(
            float(result.get("confidence", 0.0) or 0.0),
            get_policy_float("preserve_confidence_cap"),
        )
        return result

    target_type = target_node_type(kg_loader, target) or ""
    candidate_keys = {_normalize_key(c) for c in candidate_labels}
    if target and not target_type and _normalize_key(target) in candidate_keys:
        target_type = context.obj_type

    type_allowed = (
        not target_type
        or target_type in context.allowed_target_types
        or types_compatible_dynamic(context.obj_type, target_type, type_token_index)
    )
    if target and not type_allowed:
        replacement = ground_target_from_rationale(rationale, ranked, kg_loader)
        replacement_type = target_node_type(kg_loader, replacement or "") or ""
        if replacement and (
            replacement_type in context.allowed_target_types
            or types_compatible_dynamic(context.obj_type, replacement_type, type_token_index)
        ):
            result["target_object"] = replacement
            result["rationale"] = (
                f"{rationale} Type-safe grounding applied ({context.obj_type} -> {replacement})."
            ).strip()
            target = replacement
            target_type = replacement_type
            type_allowed = True

    if target and not type_allowed:
        for candidate in ranked:
            candidate_type = target_node_type(kg_loader, candidate) or ""
            if candidate_type in context.allowed_target_types or types_compatible_dynamic(
                context.obj_type, candidate_type, type_token_index
            ):
                result["target_object"] = candidate
                result["rationale"] = (
                    f"{rationale} Replaced incompatible target with {candidate}."
                ).strip()
                target = candidate
                target_type = candidate_type
                type_allowed = True
                break

    min_fitness = get_policy_float("substitution_min_fitness")
    fitness = substitution_fitness(
        context,
        target or "",
        kg_loader,
        type_token_index,
        caption_tokens=caption_tokens,
        catalog_candidates=candidate_labels,
    )
    if target and fitness < min_fitness:
        if ranked:
            best = max(
                ranked,
                key=lambda label: substitution_fitness(
                    context,
                    label,
                    kg_loader,
                    type_token_index,
                    caption_tokens=caption_tokens,
                    catalog_candidates=candidate_labels,
                ),
            )
            best_fitness = substitution_fitness(
                context,
                best,
                kg_loader,
                type_token_index,
                caption_tokens=caption_tokens,
                catalog_candidates=candidate_labels,
            )
            if best_fitness >= min_fitness:
                result["target_object"] = best
                result["rationale"] = (
                    f"{rationale} Selected highest signal-fitness candidate {best}."
                ).strip()
                target = best
                fitness = best_fitness
            else:
                type_allowed = False
        else:
            type_allowed = False

    if target and not type_allowed:
        result["action"] = "preserve"
        result["target_object"] = source_label
        result["rationale"] = (
            f"{rationale} No type/signal-compatible substitute (fitness={fitness:.2f}); preserved."
        ).strip()
        result["confidence"] = min(
            float(result.get("confidence", 0.0) or 0.0),
            get_policy_float("preserve_confidence_cap"),
        )
        return result

    min_overlap = get_policy_int("rationale_target_min_token_overlap")
    if (
        target
        and rationale
        and ranked
        and _rationale_target_overlap(rationale, target) < min_overlap
    ):
        aligned = ground_target_from_rationale(rationale, ranked, kg_loader)
        if aligned:
            result["target_object"] = aligned

    return result


def _scene_token_rules_for_culture(
    scene_token_rules: Optional[List[Dict[str, Any]]],
    target_culture: str,
) -> List[Dict[str, Any]]:
    if not scene_token_rules or not target_culture:
        return []
    culture_key = _normalize_key(target_culture)
    matched: List[Dict[str, Any]] = []
    for rule in scene_token_rules:
        if not isinstance(rule, dict):
            continue
        rule_culture = _normalize_key(str(rule.get("target_culture") or ""))
        if rule_culture and rule_culture != culture_key:
            continue
        matched.append(rule)
    return matched


def select_scene_adaptation(
    scene_context: str,
    scene_candidates: List[Dict[str, Any]],
    scene_token_rules: Optional[List[Dict[str, Any]]] = None,
    target_culture: str = "",
) -> Dict[str, Any]:
    if not scene_candidates:
        return {}
    context_key = _normalize_key(scene_context)
    if not context_key:
        return dict(scene_candidates[0])

    context_tokens = set(context_key.split())
    active_rules = _scene_token_rules_for_culture(scene_token_rules, target_culture)
    preferred_scenes: Set[str] = set()
    blocked_scenes: Set[str] = set()
    rule_bonus = 0
    for rule in active_rules:
        source_tokens = {
            _normalize_key(str(token))
            for token in (rule.get("source_tokens") or [])
            if str(token).strip()
        }
        if source_tokens and not context_tokens.intersection(source_tokens):
            continue
        try:
            rule_bonus = max(rule_bonus, int(rule.get("match_bonus", 3)))
        except (TypeError, ValueError):
            rule_bonus = max(rule_bonus, 3)
        preferred_scenes.update(
            _normalize_key(str(name))
            for name in (rule.get("preferred_scenes") or [])
            if str(name).strip()
        )
        blocked_scenes.update(
            _normalize_key(str(name))
            for name in (rule.get("blocked_scenes") or [])
            if str(name).strip()
        )

    best = scene_candidates[0]
    best_score = -1
    for candidate in scene_candidates:
        scene_name = _normalize_key(candidate.get("name"))
        if blocked_scenes and scene_name in blocked_scenes:
            continue
        element_text = " ".join(
            _normalize_key(value) for value in (candidate.get("elements") or []) if value
        )
        scene_tokens = set(scene_name.split())
        scene_tokens.update(element_text.split())
        score = len(context_tokens.intersection(scene_tokens))
        if scene_name in preferred_scenes:
            score += rule_bonus
        if score > best_score:
            best_score = score
            best = candidate
    if best_score < 0:
        return dict(scene_candidates[0])
    return dict(best)


def reconcile_preservations_and_transformations(
    transformations: List[Any],
    preservations: List[Any],
) -> List[Any]:
    transformed = {_normalize_key(getattr(t, "original_object", "")) for t in transformations}
    reconciled = []
    for item in preservations:
        if _normalize_key(getattr(item, "original_object", "")) in transformed:
            continue
        reconciled.append(item)
    return reconciled
