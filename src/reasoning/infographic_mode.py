"""Infographic/document mode detection and poster region helpers."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from src.reasoning.engine_utils import normalize_key
from src.reasoning.kg_reasoning_support import collect_heuristic_tokens, is_flag_dominant_scene
from src.reasoning.policy_config import get_policy, get_policy_list
from src.reasoning.prompt_config import get_prompt_list


def infographic_cultural_cue_tokens(
    kg_loader=None,
    target_culture: str = "",
) -> Set[str]:
    if kg_loader is not None:
        return collect_heuristic_tokens(kg_loader, "infographic_cultural_cues", target_culture)
    return {
        str(t).strip().lower()
        for t in get_prompt_list("tokens.infographic_cultural_cues", [])
        if str(t).strip()
    }


def is_infographic_mode(scene_graph: Dict[str, Any], kg_loader=None) -> bool:
    if kg_loader is not None and is_flag_dominant_scene(scene_graph, kg_loader):
        return False
    mode_cfg = get_policy("infographic_mode")
    if not isinstance(mode_cfg, dict):
        mode_cfg = {}
    min_confidence = float(mode_cfg.get("min_confidence", 0.5))
    min_text_count = int(mode_cfg.get("min_text_count", 6))
    min_icon_clusters = int(mode_cfg.get("min_icon_cluster_count", 3))
    image_info = scene_graph.get("image_type") if isinstance(scene_graph.get("image_type"), dict) else {}
    image_type = ((image_info or {}).get("type") or "").lower()
    confidence = float((image_info or {}).get("confidence", 1.0) if "confidence" in (image_info or {}) else 1.0)
    quality_flags = set((image_info or {}).get("quality_flags") or [])
    extracted = ((scene_graph.get("text") or {}).get("extracted") or [])
    text_count = len(extracted) if isinstance(extracted, list) else 0
    analysis = scene_graph.get("infographic_analysis") or {}
    icon_cluster_count = int(analysis.get("icon_cluster_count", 0) or 0)
    if image_type == "infographic":
        return (
            confidence >= min_confidence
            or text_count >= min_text_count
            or icon_cluster_count >= min_icon_clusters
        )
    if image_type == "document":
        return text_count >= min_text_count and "low_confidence_image_type" not in quality_flags
    if image_type == "ui":
        return True
    photo_like_types = {
        str(t).strip().lower()
        for t in get_policy_list("infographic_mode.photo_like_image_types")
        if str(t).strip()
    }
    if image_type in photo_like_types:
        return text_count >= min_text_count
    if analysis.get("enabled") and icon_cluster_count >= min_icon_clusters:
        return True
    return text_count >= min_text_count


def is_ambiguous_person_in_infographic(
    infographic_mode: bool, obj_label: str, obj: Dict[str, Any], scene_context: str
) -> bool:
    if not infographic_mode:
        return False
    person_labels = {normalize_key(v) for v in get_policy_list("detector_person_labels")}
    person_labels.update({"people", "man", "woman", "child"})
    if normalize_key(obj_label) not in person_labels:
        return False
    mode_cfg = get_policy("infographic_mode")
    if not isinstance(mode_cfg, dict):
        mode_cfg = {}
    confidence = float(obj.get("confidence", 0.0) or 0.0)
    min_conf = float(mode_cfg.get("person_min_confidence", 0.72))
    context_tokens = [
        str(t).strip().lower()
        for t in (mode_cfg.get("person_context_tokens") or [])
        if str(t).strip()
    ]
    has_context = any(token in scene_context.lower() for token in context_tokens)
    return confidence < min_conf or not has_context


def should_preserve_non_text_in_infographic(
    infographic_mode: bool,
    obj_type: str,
    obj: Dict[str, Any],
    kg_loader=None,
    target_culture: str = "",
) -> bool:
    """In infographic mode, preserve unknown objects unless culturally meaningful icons."""
    if not infographic_mode:
        return False

    obj_type_upper = (obj_type or "").upper()
    if obj_type_upper in {"TEXT", "SYMBOL", "ART"}:
        return False

    mode_cfg = get_policy("infographic_mode")
    if not isinstance(mode_cfg, dict):
        mode_cfg = {}
    semantic_preserve = {
        str(t).strip().lower()
        for t in (mode_cfg.get("semantic_preserve_types") or [])
        if str(t).strip()
    }
    semantic_type = (obj.get("semantic_type") or "").lower()
    confidence = float(obj.get("confidence", 0.0) or 0.0)
    has_icon_anchor = semantic_type in semantic_preserve or obj.get("icon_cluster_id") is not None
    label_text = str(obj.get("label") or obj.get("class_name") or "").lower()
    has_cultural_cue = any(
        token in label_text
        for token in infographic_cultural_cue_tokens(kg_loader, target_culture)
    )

    if has_cultural_cue:
        return False

    preserve_min_conf = float(mode_cfg.get("preserve_min_confidence_with_icon", 0.65))
    if obj_type_upper in {"FOOD", "SPORT", "CLOTHING"} and has_icon_anchor and confidence >= preserve_min_conf:
        return False

    return True


def infer_food_term_from_text(
    full_text: str,
    label_to_type: Optional[Dict[str, str]] = None,
    kb_entry: Optional[Any] = None,
) -> Optional[str]:
    """Infer source food term from OCR/scene text using KB mappings."""
    text = (full_text or "").lower()
    if not text:
        return None

    food_terms: Set[str] = set()
    for label, obj_type in (label_to_type or {}).items():
        if str(obj_type).upper() == "FOOD" and isinstance(label, str) and label.strip():
            food_terms.add(label.strip().lower())

    if kb_entry is not None:
        try:
            subs = (kb_entry.substitutions or {}).get("FOOD", [])
            for se in subs:
                src = getattr(se, "source", None)
                if isinstance(src, str) and src.strip():
                    food_terms.add(src.strip().lower())
        except Exception:
            pass

    if not food_terms:
        return None

    for term in sorted(food_terms, key=lambda t: len(t), reverse=True):
        pattern = r"\b" + re.escape(term) + r"s?\b"
        if re.search(pattern, text):
            return term
    return None


def extract_food_terms_from_text(
    full_text: str,
    label_to_type: Optional[Dict[str, str]] = None,
    kb_entry: Optional[Any] = None,
) -> List[str]:
    """Return all FOOD terms found in text using dynamic KG mappings."""
    text = (full_text or "").lower()
    if not text:
        return []
    food_terms: Set[str] = set()
    for label, obj_type in (label_to_type or {}).items():
        if str(obj_type).upper() == "FOOD" and isinstance(label, str) and label.strip():
            food_terms.add(label.strip().lower())
    if kb_entry is not None:
        try:
            subs = (kb_entry.substitutions or {}).get("FOOD", [])
            for se in subs:
                src = getattr(se, "source", None)
                if isinstance(src, str) and src.strip():
                    food_terms.add(src.strip().lower())
        except Exception:
            pass

    hits: List[str] = []
    for term in sorted(food_terms, key=lambda t: len(t), reverse=True):
        pattern = r"\b" + re.escape(term) + r"s?\b"
        if re.search(pattern, text):
            hits.append(term)
    return hits


def infer_row_label_bboxes(extracted: List[Dict[str, Any]]) -> List[List[int]]:
    """Infer row-label anchors using OCR geometry only."""
    boxes: List[List[int]] = []
    for item in extracted or []:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
        except Exception:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
    if len(boxes) < 2:
        return []

    x1_vals = [b[0] for b in boxes]
    x1_min, x1_max = min(x1_vals), max(x1_vals)
    x_span = max(1, x1_max - x1_min)
    row_cfg = get_policy("infographic_mode.row_geometry")
    if not isinstance(row_cfg, dict):
        row_cfg = {}
    left_band_max = x1_min + int(float(row_cfg.get("left_band_ratio", 0.35)) * x_span)
    max_width = max((b[2] - b[0]) for b in boxes)

    candidates: List[List[int]] = []
    for b in boxes:
        x1, y1, x2, y2 = b
        w = x2 - x1
        h = y2 - y1
        if x1 > left_band_max:
            continue
        if h < int(row_cfg.get("min_row_height", 10)):
            continue
        if w > int(float(row_cfg.get("max_row_width_ratio", 0.75)) * max(1, max_width)):
            continue
        candidates.append(b)

    candidates.sort(key=lambda b: (b[1], b[0]))
    merge_gap = int(row_cfg.get("merge_gap_px", 6))
    merged: List[List[int]] = []
    for b in candidates:
        if not merged:
            merged.append(b)
            continue
        prev = merged[-1]
        if abs(b[1] - prev[1]) <= merge_gap:
            prev_w = prev[2] - prev[0]
            cur_w = b[2] - b[0]
            if (b[0], -cur_w) < (prev[0], -prev_w):
                merged[-1] = b
            continue
        merged.append(b)
    return merged
