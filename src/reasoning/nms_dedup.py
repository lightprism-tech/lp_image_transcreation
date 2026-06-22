"""Object NMS deduplication and flag-tile merging."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.reasoning.kg_reasoning_support import (
    get_flag_substitution_settings,
    is_clip_flag_detector_object,
)

logger = logging.getLogger(__name__)


def compute_iou(box_a: List, box_b: List) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    if inter_area <= 0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    denom = area_a + area_b - inter_area
    return float(inter_area / denom) if denom > 0 else 0.0


def merge_adjacent_flag_objects(
    objects: List[Dict[str, Any]],
    kg_loader=None,
) -> List[Dict[str, Any]]:
    """Merge same-country flag tiles that overlap or stack from grid detection."""
    settings = get_flag_substitution_settings(kg_loader) if kg_loader else {}
    gap_px = int(settings.get("merge_gap_px") or 12)
    min_iou = float(settings.get("merge_min_iou") or 0.15)
    max_area_ratio = float(settings.get("max_merged_area_ratio") or 0.25)
    flags = []
    non_flags = []
    for obj in objects:
        if is_clip_flag_detector_object(obj):
            flags.append(obj)
        else:
            non_flags.append(obj)

    if len(flags) <= 1:
        return objects

    image_shape = None
    for obj in objects:
        seg = obj.get("segmentation") or {}
        if isinstance(seg, dict) and seg.get("area_ratio"):
            area_px = seg.get("area_px", 0)
            area_ratio = seg.get("area_ratio", 0)
            if area_ratio > 0 and area_px > 0:
                image_shape = area_px / area_ratio
                break

    def _aligned_and_adjacent(a: List, b: List) -> bool:
        ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
        bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
        aw, ah = ax2 - ax1, ay2 - ay1
        bw, bh = bx2 - bx1, by2 - by1

        same_x = abs(ax1 - bx1) < gap_px and abs(ax2 - bx2) < gap_px
        y_gap = max(ay1, by1) - min(ay2, by2)
        vert_stack = same_x and -gap_px <= y_gap <= gap_px

        same_y = abs(ay1 - by1) < gap_px and abs(ay2 - by2) < gap_px
        x_gap = max(ax1, bx1) - min(ax2, bx2)
        horiz_stack = same_y and -gap_px <= x_gap <= gap_px

        return vert_stack or horiz_stack

    def _should_merge_flags(a: List, b: List) -> bool:
        if _aligned_and_adjacent(a, b):
            return True
        return compute_iou(a, b) >= min_iou

    def _union(a: List, b: List) -> List:
        return [
            min(float(a[0]), float(b[0])),
            min(float(a[1]), float(b[1])),
            max(float(a[2]), float(b[2])),
            max(float(a[3]), float(b[3])),
        ]

    merged_flags: List[Dict[str, Any]] = []
    for flag in sorted(flags, key=lambda f: f.get("confidence", 0), reverse=True):
        bbox = flag.get("bbox", [])
        if len(bbox) < 4:
            merged_flags.append(flag)
            continue
        label = flag.get("detector_label") or flag.get("label") or ""
        did_merge = False
        for existing in merged_flags:
            e_label = existing.get("detector_label") or existing.get("label") or ""
            e_bbox = existing.get("bbox", [])
            if len(e_bbox) < 4 or label != e_label:
                continue
            if not _should_merge_flags(bbox, e_bbox):
                continue
            candidate = _union(bbox, e_bbox)
            cw = candidate[2] - candidate[0]
            ch = candidate[3] - candidate[1]
            if image_shape and (cw * ch) / image_shape > max_area_ratio:
                continue
            existing["bbox"] = candidate
            existing["confidence"] = max(
                existing.get("confidence", 0), flag.get("confidence", 0),
            )
            did_merge = True
            logger.info(
                "Merged adjacent flag tiles: %s -> bbox=%s",
                label, candidate,
            )
            break
        if not did_merge:
            merged_flags.append(dict(flag))

    if len(merged_flags) < len(flags):
        logger.info(
            "Flag tile merge: %d -> %d flag objects",
            len(flags), len(merged_flags),
        )

    return non_flags + merged_flags


def nms_dedup_objects(
    objects: List[Dict[str, Any]],
    iou_threshold: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Class-agnostic NMS on scene objects.

    Flags are processed independently: they can be suppressed by non-flag objects
    but cannot suppress non-flag objects.
    """
    flags = [o for o in objects if str(o.get("semantic_type", "")).lower() == "flag"]
    non_flags = [o for o in objects if str(o.get("semantic_type", "")).lower() != "flag"]
    sorted_non_flags = sorted(non_flags, key=lambda o: float(o.get("confidence", 0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    suppressed_count = 0
    for obj in sorted_non_flags:
        bbox = obj.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            kept.append(obj)
            continue
        overlap = False
        for existing in kept:
            ex_bbox = existing.get("bbox")
            if not isinstance(ex_bbox, list) or len(ex_bbox) < 4:
                continue
            if compute_iou(bbox, ex_bbox) >= iou_threshold:
                overlap = True
                break
        if overlap:
            suppressed_count += 1
            logger.info(
                "NMS suppressed: label=%s conf=%.3f (overlaps higher-confidence detection)",
                obj.get("label") or obj.get("class_name"),
                float(obj.get("confidence", 0)),
            )
        else:
            kept.append(obj)
    kept_flags = []
    for flag in flags:
        bbox = flag.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            kept_flags.append(flag)
            continue
        overlap = any(
            isinstance(ex.get("bbox"), list)
            and len(ex.get("bbox", [])) >= 4
            and compute_iou(bbox, ex["bbox"]) >= iou_threshold
            for ex in kept
        )
        if overlap:
            suppressed_count += 1
            logger.info(
                "NMS suppressed flag: label=%s conf=%.3f (overlaps non-flag detection)",
                flag.get("label") or flag.get("class_name"),
                float(flag.get("confidence", 0)),
            )
        else:
            kept_flags.append(flag)
    result = kept + kept_flags
    if suppressed_count:
        logger.info("NMS dedup: %d -> %d objects (%d suppressed)", len(objects), len(result), suppressed_count)
    return result
