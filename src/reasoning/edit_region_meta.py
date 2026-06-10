"""
Placement and size hints for bbox-localized edits (Stage 2 plan + Stage 3 prompts).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.reasoning.policy_config import get_policy_float, get_policy_int


def _coerce_positive_int(value: Any) -> Optional[int]:
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def infer_scene_canvas_size(scene_graph: Dict[str, Any]) -> Tuple[int, int]:
    """Infer canvas dimensions from layout, metadata, or object bboxes."""
    metadata = scene_graph.get("metadata") if isinstance(scene_graph.get("metadata"), dict) else {}
    layout = scene_graph.get("layout") if isinstance(scene_graph.get("layout"), dict) else {}
    width = _coerce_positive_int(
        scene_graph.get("width") or metadata.get("width") or (layout.get("image_shape") or [None])[0]
    )
    height = _coerce_positive_int(
        scene_graph.get("height") or metadata.get("height") or (layout.get("image_shape") or [None, None])[1]
    )
    if width and height:
        return width, height

    max_x = 0.0
    max_y = 0.0

    def collect_bbox(bbox: Any) -> None:
        nonlocal max_x, max_y
        if isinstance(bbox, list) and len(bbox) >= 4:
            try:
                max_x = max(max_x, float(bbox[0]), float(bbox[2]))
                max_y = max(max_y, float(bbox[1]), float(bbox[3]))
            except (TypeError, ValueError):
                return

    for obj in scene_graph.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        edit_region = obj.get("edit_region") if isinstance(obj.get("edit_region"), dict) else {}
        collect_bbox(edit_region.get("bbox") or obj.get("bbox"))

    inferred_width = _coerce_positive_int(max_x)
    inferred_height = _coerce_positive_int(max_y)
    return (
        inferred_width or get_policy_int("default_canvas_width"),
        inferred_height or get_policy_int("default_canvas_height"),
    )


def _normalize_bbox(bbox: Any) -> Optional[List[int]]:
    if not isinstance(bbox, list) or len(bbox) < 4:
        return None
    try:
        return [int(round(float(v))) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None


def describe_bbox_placement(bbox: List[int], canvas_width: int, canvas_height: int) -> str:
    x1, y1, x2, y2 = bbox
    width = max(1, int(canvas_width))
    height = max(1, int(canvas_height))
    center_x = ((x1 + x2) / 2.0) / width
    center_y = ((y1 + y2) / 2.0) / height

    left_th = get_policy_float("edit_region_meta.placement_left_threshold")
    right_th = get_policy_float("edit_region_meta.placement_right_threshold")
    top_th = get_policy_float("edit_region_meta.placement_top_threshold")
    bottom_th = get_policy_float("edit_region_meta.placement_bottom_threshold")

    if center_x < left_th:
        horizontal = "left"
    elif center_x > right_th:
        horizontal = "right"
    else:
        horizontal = "center"

    if center_y < top_th:
        vertical = "upper"
    elif center_y > bottom_th:
        vertical = "lower"
    else:
        vertical = "middle"

    if horizontal == "center" and vertical == "middle":
        return "center of frame"
    return f"{vertical} {horizontal} of frame"


def describe_bbox_size(bbox: List[int], canvas_width: int, canvas_height: int) -> str:
    x1, y1, x2, y2 = bbox
    area = max(1.0, float(x2 - x1) * float(y2 - y1))
    canvas_area = max(1.0, float(canvas_width) * float(canvas_height))
    ratio = area / canvas_area
    pct = int(round(ratio * 100))

    small_max = get_policy_float("edit_region_meta.size_small_max_ratio")
    medium_max = get_policy_float("edit_region_meta.size_medium_max_ratio")

    if ratio <= small_max:
        size_word = "small"
    elif ratio <= medium_max:
        size_word = "medium"
    else:
        size_word = "large"
    return f"{size_word} region (~{pct}% of image area)"


def resolve_effective_edit_bbox(obj: Dict[str, Any]) -> Optional[List[int]]:
    """
    Prefer visually refined edit_region bbox over raw detector bbox.
    Stage 3 and the edit plan should use the same box the refiner chose.
    """
    edit_region = obj.get("edit_region") if isinstance(obj.get("edit_region"), dict) else {}
    return _normalize_bbox(edit_region.get("bbox") or obj.get("bbox"))


def resolve_effective_polygon(obj: Dict[str, Any]) -> Optional[List[Any]]:
    """
    Return SAM (or refined) polygon points for Stage 2/3 inpaint masks.

    Prefers segmentation.polygon when enabled; falls back to a top-level polygon field.
    """
    segmentation = obj.get("segmentation") if isinstance(obj.get("segmentation"), dict) else {}
    if segmentation.get("enabled"):
        polygon = segmentation.get("polygon")
        if isinstance(polygon, list) and len(polygon) >= 3:
            return polygon
    polygon = obj.get("polygon")
    if isinstance(polygon, list) and len(polygon) >= 3:
        return polygon
    return None


def resolve_edit_region_constraints(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Build constraint payload shared by Stage 2 transformations and Stage 3 replace actions."""
    constraints: Dict[str, Any] = {}
    edit_region = obj.get("edit_region")
    if isinstance(edit_region, dict):
        constraints["edit_region"] = dict(edit_region)
    detector_bbox = obj.get("detector_bbox")
    if isinstance(detector_bbox, list) and len(detector_bbox) >= 4:
        constraints["detector_bbox"] = list(detector_bbox[:4])
    for key in ("detector_backend", "detector_label"):
        if obj.get(key):
            constraints[key] = obj.get(key)
    segmentation = obj.get("segmentation")
    if isinstance(segmentation, dict):
        constraints["segmentation"] = dict(segmentation)
    polygon = resolve_effective_polygon(obj)
    if polygon:
        constraints["polygon"] = polygon
    return constraints


def build_transformation_region_meta(
    obj: Dict[str, Any],
    scene_graph: Dict[str, Any],
) -> Dict[str, Any]:
    """Attach object_id, bbox, polygon, and placement hints for localized edits."""
    bbox = resolve_effective_edit_bbox(obj)
    meta: Dict[str, Any] = {}
    object_id = obj.get("id")
    if object_id is not None:
        meta["object_id"] = object_id
    if bbox:
        meta["bbox"] = bbox
        canvas_w, canvas_h = infer_scene_canvas_size(scene_graph)
        meta["placement"] = describe_bbox_placement(bbox, canvas_w, canvas_h)
        meta["size"] = describe_bbox_size(bbox, canvas_w, canvas_h)
    polygon = resolve_effective_polygon(obj)
    if polygon:
        meta["polygon"] = polygon
    segmentation = obj.get("segmentation")
    if isinstance(segmentation, dict):
        meta["segmentation"] = dict(segmentation)
    edit_region = obj.get("edit_region")
    if isinstance(edit_region, dict):
        meta["edit_region"] = dict(edit_region)
    detector_bbox = obj.get("detector_bbox")
    if isinstance(detector_bbox, list) and len(detector_bbox) >= 4:
        meta["detector_bbox"] = list(detector_bbox[:4])
    return meta
