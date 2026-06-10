"""
Derive edit-friendly bounding boxes from SAM polygons and detector boxes.

Detector boxes are axis-aligned rectangles; SAM polygons better match object shape.
Stage 2/3 still use a bbox for cropping, but we can union detector + SAM coverage
so the full object is included before refinement.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from perception.config.policy_config import cfg_bool, cfg_float, cfg_str, sam_bbox_sync_cfg

logger = logging.getLogger(__name__)

BBox = List[int]


def bbox_from_polygon(
    polygon: Any,
    image_width: int,
    image_height: int,
) -> Optional[BBox]:
    if not isinstance(polygon, list) or len(polygon) < 3:
        return None
    xs: List[float] = []
    ys: List[float] = []
    for point in polygon:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            try:
                xs.append(float(point[0]))
                ys.append(float(point[1]))
            except (TypeError, ValueError):
                continue
        elif isinstance(point, dict):
            try:
                xs.append(float(point.get("x")))
                ys.append(float(point.get("y")))
            except (TypeError, ValueError):
                continue
    if not xs or not ys:
        return None
    return _clip_bbox(
        [
            int(round(min(xs))),
            int(round(min(ys))),
            int(round(max(xs))),
            int(round(max(ys))),
        ],
        image_width,
        image_height,
    )


def pad_bbox(
    bbox: BBox,
    pad_ratio: float,
    image_width: int,
    image_height: int,
) -> BBox:
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    pad_x = int(round(w * pad_ratio))
    pad_y = int(round(h * pad_ratio))
    return _clip_bbox(
        [x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y],
        image_width,
        image_height,
    )


def union_bbox(a: BBox, b: BBox) -> BBox:
    return [
        min(a[0], b[0]),
        min(a[1], b[1]),
        max(a[2], b[2]),
        max(a[3], b[3]),
    ]


def _bbox_area(bbox: BBox) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _parse_bbox(bbox: Any) -> Optional[BBox]:
    if not isinstance(bbox, list) or len(bbox) < 4:
        return None
    try:
        return [int(round(float(v))) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None


def _clip_bbox(bbox: BBox, image_width: int, image_height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    left = max(0, min(x1, x2, image_width))
    right = max(0, min(max(x1, x2), image_width))
    top = max(0, min(y1, y2, image_height))
    bottom = max(0, min(max(y1, y2), image_height))
    if right <= left or bottom <= top:
        return [0, 0, 0, 0]
    return [left, top, right, bottom]


def _resolve_policy(policy: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(policy, dict) and policy:
        return policy
    return sam_bbox_sync_cfg()


def sync_detection_bbox_from_segmentation(
    obj: Dict[str, Any],
    image_width: int,
    image_height: int,
    policy: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Align object bbox with SAM polygon coverage while preserving detector_bbox.

    coverage_mode:
      - union: bbox covers both detector and SAM (full object, default)
      - tight: SAM polygon bbox with padding only
      - expand_small: union when SAM area is much smaller than detector
    """
    cfg = _resolve_policy(policy)
    if not cfg_bool(cfg, "enabled"):
        return False

    source_bbox = _parse_bbox(obj.get("bbox"))
    if not source_bbox or source_bbox == [0, 0, 0, 0]:
        return False

    if "detector_bbox" not in obj:
        obj["detector_bbox"] = list(source_bbox)

    segmentation = obj.get("segmentation") if isinstance(obj.get("segmentation"), dict) else {}
    if not segmentation.get("enabled"):
        return False

    min_sam_score = cfg_float(cfg, "min_sam_score")
    sam_score = float(segmentation.get("score", 0.0) or 0.0)
    if sam_score < min_sam_score:
        return False

    polygon = segmentation.get("polygon")
    sam_bbox = bbox_from_polygon(polygon, image_width, image_height)
    if not sam_bbox or sam_bbox == [0, 0, 0, 0]:
        return False

    pad_ratio = cfg_float(cfg, "pad_ratio")
    sam_bbox = pad_bbox(sam_bbox, pad_ratio, image_width, image_height)

    coverage_mode = cfg_str(cfg, "coverage_mode").lower()
    min_sam_area_ratio = cfg_float(cfg, "min_sam_area_ratio")
    source_area = max(1, _bbox_area(source_bbox))
    sam_area = _bbox_area(sam_bbox)

    if coverage_mode == "tight":
        chosen = sam_bbox
    elif coverage_mode == "expand_small":
        chosen = union_bbox(source_bbox, sam_bbox) if sam_area < source_area * min_sam_area_ratio else sam_bbox
    else:
        chosen = union_bbox(source_bbox, sam_bbox)

    if chosen == source_bbox:
        return False

    obj["bbox"] = list(chosen)
    obj["bbox_source"] = "sam_coverage_sync"
    obj["edit_region"] = {
        "bbox": list(chosen),
        "source_bbox": list(source_bbox),
        "refinement_source": "stage1_sam_coverage",
        "region_kind": "object",
        "confidence": round(sam_score, 4),
        "coverage_mode": coverage_mode,
    }
    logger.debug(
        "SAM bbox sync object id=%s mode=%s detector=%s sam=%s -> %s",
        obj.get("id"),
        coverage_mode,
        source_bbox,
        sam_bbox,
        chosen,
    )
    return True


def sync_objects_bbox_from_segmentation(
    objects: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    policy: Optional[Dict[str, Any]] = None,
) -> int:
    updated = 0
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if sync_detection_bbox_from_segmentation(obj, image_width, image_height, policy):
            updated += 1
    return updated
