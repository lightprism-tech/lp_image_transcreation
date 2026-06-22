"""
Pre-inpaint checks for localized edit regions.

Rejects boxes that are too large, too small, or implausible for the object type
before they can corrupt the final composite.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.reasoning.kg_reasoning_support import is_flag_edit_context


def _bbox_area(bbox: List[int]) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def union_bbox(a: List[int], b: List[int]) -> List[int]:
    """Axis-aligned union of two [x1, y1, x2, y2] boxes."""
    return [
        min(a[0], b[0]),
        min(a[1], b[1]),
        max(a[2], b[2]),
        max(a[3], b[3]),
    ]


def _policy_float(policy: Dict[str, Any], key: str) -> float:
    if key not in policy:
        raise KeyError(f"Missing edit_region_policy key: {key}")
    return float(policy[key])


def _policy_int(policy: Dict[str, Any], key: str) -> int:
    if key not in policy:
        raise KeyError(f"Missing edit_region_policy key: {key}")
    return int(policy[key])


def assess_inpaint_bbox(
    bbox: List[int],
    image_width: int,
    image_height: int,
    policy: Optional[Dict[str, Any]] = None,
    constraints: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """
    Return (ok, reason). When ok is False, Stage 3 should skip inpainting for this action.
    """
    if not isinstance(policy, dict) or not policy:
        return False, "missing_edit_region_policy"
    constraints = constraints if isinstance(constraints, dict) else {}

    if image_width <= 0 or image_height <= 0:
        return False, "invalid_image_dimensions"

    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    if width < _policy_int(policy, "min_bbox_width_px"):
        return False, "bbox_too_narrow"
    if height < _policy_int(policy, "min_bbox_height_px"):
        return False, "bbox_too_short"

    image_area = float(image_width * image_height)
    area_ratio = _bbox_area(bbox) / image_area if image_area > 0 else 0.0
    if area_ratio < _policy_float(policy, "min_area_ratio"):
        return False, "bbox_area_too_small"
    if area_ratio > _policy_float(policy, "max_replace_area_ratio"):
        return False, "bbox_area_too_large"

    edit_region = constraints.get("edit_region")
    if isinstance(edit_region, dict):
        source_bbox = edit_region.get("source_bbox")
        if isinstance(source_bbox, list) and len(source_bbox) >= 4:
            try:
                source_area = max(
                    1,
                    int(round(float(source_bbox[2]) - float(source_bbox[0])))
                    * int(round(float(source_bbox[3]) - float(source_bbox[1]))),
                )
                shrink = 1.0 - (_bbox_area(bbox) / source_area)
                if shrink > _policy_float(policy, "max_shrink_from_detector_ratio"):
                    return False, "bbox_over_shrunk_vs_detector"
            except (TypeError, ValueError):
                pass

    is_flag = is_flag_edit_context(
        object_type=str(constraints.get("object_type") or ""),
        new_label=str(constraints.get("new_label") or ""),
        source_label=str(constraints.get("original_label") or ""),
        detector_label=str(constraints.get("detector_label") or ""),
        detector_backend=str(constraints.get("detector_backend") or ""),
    )
    if is_flag:
        aspect = width / max(1, height)
        min_aspect = _policy_float(policy, "flag_min_aspect_ratio")
        max_aspect = _policy_float(policy, "flag_max_aspect_ratio")
        if aspect < min_aspect or aspect > max_aspect:
            return False, "flag_bbox_bad_aspect"

    return True, ""
