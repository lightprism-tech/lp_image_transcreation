"""
Refine edit regions (object and OCR bboxes) using the source image and SAM polygons.

Visual evidence takes priority over detector/OCR boxes when they disagree materially.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.reasoning.kg_reasoning_support import is_flag_object_dict
from src.reasoning.policy_config import get_policy_bool, get_policy_float, get_policy_int

logger = logging.getLogger(__name__)

BBox = List[int]


def refine_scene_graph_edit_regions(
    scene_graph: Dict[str, Any],
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Refine object and text bounding boxes in-place from image pixels and segmentation.

    Returns a summary dict with counts and per-region notes.
    """
    summary: Dict[str, Any] = {
        "enabled": False,
        "image_loaded": False,
        "objects_refined": 0,
        "text_regions_refined": 0,
        "skipped": 0,
        "notes": [],
    }
    if not _refinement_enabled():
        summary["enabled"] = False
        summary["skip_reason"] = "disabled_by_policy"
        return summary

    summary["enabled"] = True
    resolved_path = _resolve_image_path(scene_graph, image_path)
    if not resolved_path:
        summary["skip_reason"] = "image_path_unavailable"
        logger.info("Edit region refinement skipped: no readable image path")
        return summary

    image = _load_image_bgr(resolved_path)
    if image is None:
        summary["skip_reason"] = "image_load_failed"
        logger.warning("Edit region refinement skipped: could not load %s", resolved_path)
        return summary

    summary["image_loaded"] = True
    height, width = image.shape[:2]
    object_boxes: List[BBox] = []

    objects = scene_graph.get("objects")
    if isinstance(objects, list):
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            refined, note = _refine_object_region(obj, image, width, height)
            if refined:
                summary["objects_refined"] += 1
                if note:
                    summary["notes"].append(note)
            else:
                summary["skipped"] += 1
            bbox = _parse_bbox(obj.get("bbox"))
            if bbox:
                object_boxes.append(bbox)

    text_section = scene_graph.get("text")
    if isinstance(text_section, dict):
        for collection in ("extracted",):
            items = text_section.get(collection)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                refined, note = _refine_text_region(item, image, width, height, object_boxes)
                if refined:
                    summary["text_regions_refined"] += 1
                    if note:
                        summary["notes"].append(note)
                else:
                    summary["skipped"] += 1

        regions = text_section.get("regions")
        if isinstance(regions, list):
            extracted = text_section.get("extracted") or []
            for idx, region in enumerate(regions):
                if not isinstance(region, dict):
                    continue
                if idx < len(extracted) and isinstance(extracted[idx], dict):
                    region["bbox"] = extracted[idx].get("bbox", region.get("bbox"))
                    edit_meta = extracted[idx].get("edit_region")
                    if isinstance(edit_meta, dict):
                        region["edit_region"] = dict(edit_meta)
                    continue
                refined, note = _refine_text_region(region, image, width, height, object_boxes)
                if refined:
                    summary["text_regions_refined"] += 1
                    if note:
                        summary["notes"].append(note)

    _sync_visual_regions(scene_graph)
    logger.info(
        "Edit region refinement complete: objects=%d text=%d skipped=%d image=%s",
        summary["objects_refined"],
        summary["text_regions_refined"],
        summary["skipped"],
        resolved_path,
    )
    return summary


def _refinement_enabled() -> bool:
    return get_policy_bool("edit_region_refinement.enabled")


def _refinement_float(key: str) -> float:
    return get_policy_float(f"edit_region_refinement.{key}")


def _refinement_int(key: str) -> int:
    return get_policy_int(f"edit_region_refinement.{key}")


def _refinement_bool(key: str) -> bool:
    return get_policy_bool(f"edit_region_refinement.{key}")


def _resolve_image_path(scene_graph: Dict[str, Any], image_path: Optional[str]) -> Optional[str]:
    candidates: List[str] = []
    if image_path:
        candidates.append(str(image_path))
    metadata = scene_graph.get("metadata")
    if isinstance(metadata, dict) and metadata.get("image_path"):
        candidates.append(str(metadata["image_path"]))
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return str(path.resolve())
    return None


def _load_image_bgr(path: str) -> Optional[np.ndarray]:
    try:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.warning("cv2.imread failed for %s: %s", path, exc)
        return None
    if image is None or image.size == 0:
        return None
    return image


def _refine_object_region(
    obj: Dict[str, Any],
    image: np.ndarray,
    width: int,
    height: int,
) -> Tuple[bool, str]:
    source_bbox = _parse_bbox(obj.get("bbox"))
    if not source_bbox:
        return False, ""

    candidates: List[Tuple[str, BBox, float]] = []
    segmentation = obj.get("segmentation") if isinstance(obj.get("segmentation"), dict) else {}
    polygon = segmentation.get("polygon") if isinstance(segmentation, dict) else None
    sam_score = float(segmentation.get("score", 0.0) or 0.0)
    min_sam_score = _refinement_float("min_sam_score")
    if segmentation.get("enabled") and isinstance(polygon, list) and polygon:
        poly_bbox = _bbox_from_polygon(polygon, width, height)
        if poly_bbox and sam_score >= min_sam_score:
            pad = _refinement_float("sam_bbox_pad_ratio")
            candidates.append(
                (
                    "sam_polygon",
                    _pad_bbox(poly_bbox, pad, width, height),
                    sam_score,
                )
            )

    if _refinement_bool("grabcut_enabled"):
        grabcut_bbox = _grabcut_foreground_bbox(image, source_bbox)
        if grabcut_bbox:
            candidates.append(("grabcut", grabcut_bbox, _refinement_float("grabcut_score")))

    if _refinement_bool("flag_color_refinement_enabled") and _is_flag_object(obj):
        flag_bbox = _flag_color_tight_bbox(image, source_bbox)
        if flag_bbox:
            flag_score = _refinement_float("flag_color_refinement_score")
            candidates.append(("flag_color", flag_bbox, flag_score))

    if not candidates:
        return False, ""

    prefer_visual = _refinement_bool("prefer_visual_over_detector")
    chosen_source, chosen_bbox, chosen_score = _select_best_visual_bbox(
        source_bbox,
        candidates,
        width,
        height,
        prefer_visual=prefer_visual,
        obj=obj,
    )
    if not chosen_bbox or chosen_bbox == source_bbox:
        return False, ""

    if not _bbox_change_is_material(source_bbox, chosen_bbox, width, height):
        return False, ""

    _apply_bbox_refinement(
        obj,
        source_bbox=source_bbox,
        refined_bbox=chosen_bbox,
        source=chosen_source,
        score=chosen_score,
        region_kind="object",
    )
    label = obj.get("class_name") or obj.get("label") or "object"
    return True, f"object:{label}:{chosen_source}"


def _refine_text_region(
    item: Dict[str, Any],
    image: np.ndarray,
    width: int,
    height: int,
    object_boxes: List[BBox],
) -> Tuple[bool, str]:
    if not _refinement_bool("text_trim_enabled"):
        return False, ""

    source_bbox = _parse_bbox(item.get("bbox"))
    if not source_bbox:
        return False, ""

    trimmed = _trim_text_bbox_visual(image, source_bbox)
    if not trimmed:
        return False, ""

    overlap_iou = _refinement_float("overlap_text_object_iou")
    if _overlaps_object_heavily(trimmed, object_boxes, overlap_iou):
        trimmed = _subtract_object_overlap(trimmed, object_boxes, width, height)
        if not trimmed:
            return False, ""

    prefer_visual = _refinement_bool("prefer_visual_over_ocr")
    if not prefer_visual:
        return False, ""

    if trimmed == source_bbox:
        return False, ""

    if not _bbox_change_is_material(source_bbox, trimmed, width, height):
        return False, ""

    _apply_bbox_refinement(
        item,
        source_bbox=source_bbox,
        refined_bbox=trimmed,
        source="visual_ink_trim",
        score=_refinement_float("text_trim_score"),
        region_kind="text",
    )
    preview_chars = _refinement_int("text_preview_max_chars")
    text_preview = str(item.get("text", "")).strip()[:preview_chars]
    return True, f"text:{text_preview or 'region'}:visual_ink_trim"


def _select_best_visual_bbox(
    source_bbox: BBox,
    candidates: List[Tuple[str, BBox, float]],
    width: int,
    height: int,
    prefer_visual: bool,
    obj: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[BBox], float]:
    min_area_ratio = _refinement_float("min_visual_area_ratio")
    max_shrink_ratio = _refinement_float("max_visual_shrink_ratio")
    frame_area = max(1, width * height)
    source_area = max(1, _bbox_area(source_bbox))
    source_frame_ratio = source_area / frame_area
    loose_detector_threshold = _refinement_float("loose_detector_frame_ratio")
    if source_frame_ratio >= loose_detector_threshold:
        max_shrink_ratio = _refinement_float("max_shrink_ratio_loose_detector")

    scored: List[Tuple[str, BBox, float]] = []
    flag_bonus = _refinement_float("flag_color_selection_bonus")
    material_iou_high = _refinement_float("sam_material_iou_high")
    material_area_high = _refinement_float("sam_material_area_high")
    material_confidence = _refinement_float("sam_material_confidence")
    for source, bbox, confidence in candidates:
        if not bbox:
            continue
        score = float(confidence)
        if obj and _is_flag_object(obj) and source == "flag_color":
            score += flag_bonus
        area_ratio = _bbox_area(bbox) / source_area
        if area_ratio < min_area_ratio:
            continue
        shrink_ratio = 1.0 - area_ratio
        if shrink_ratio > max_shrink_ratio:
            continue
        iou = _compute_iou(source_bbox, bbox)
        material = (iou < material_iou_high) or (
            area_ratio < material_area_high and area_ratio > min_area_ratio
        )
        if not material and prefer_visual:
            material = confidence >= material_confidence and source == "sam_polygon"
        if not material:
            continue
        scored.append((source, bbox, score))

    if not scored:
        return "", None, 0.0

    scored.sort(key=lambda row: (row[2], -_bbox_area(row[1])), reverse=True)
    if _refinement_bool("prefer_tighter_flag_bbox") and obj and _is_flag_object(obj):
        top_score = scored[0][2]
        score_floor = top_score - _refinement_float("flag_selection_score_floor_delta")
        near_top = [row for row in scored if row[2] >= score_floor]
        near_top.sort(key=lambda row: (_bbox_area(row[1]), 0 if row[0] == "flag_color" else 1))
        return near_top[0]
    return scored[0]


def _grabcut_foreground_bbox(image: np.ndarray, bbox: BBox) -> Optional[BBox]:
    x1, y1, x2, y2 = bbox
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    mask = np.zeros(roi.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    margin_ratio = _refinement_float("grabcut_margin_ratio")
    margin_x = max(2, int(margin_ratio * (x2 - x1)))
    margin_y = max(2, int(margin_ratio * (y2 - y1)))
    rect = (
        margin_x,
        margin_y,
        max(1, (x2 - x1) - 2 * margin_x),
        max(1, (y2 - y1) - 2 * margin_y),
    )
    iterations = _refinement_int("grabcut_iters")
    try:
        cv2.grabCut(roi, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    except Exception as exc:
        logger.debug("GrabCut failed: %s", exc)
        return None

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    if int(fg.sum()) < 16:
        return None

    coords = cv2.findNonZero(fg)
    if coords is None:
        return None
    rx, ry, rw, rh = cv2.boundingRect(coords)
    return _clip_bbox([x1 + rx, y1 + ry, x1 + rx + rw, y1 + ry + rh], image.shape[1], image.shape[0])


def _trim_text_bbox_visual(image: np.ndarray, bbox: BBox) -> Optional[BBox]:
    x1, y1, x2, y2 = bbox
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_threshold = _refinement_int("text_ink_threshold")
    row_hits = np.where(binary.sum(axis=1) >= ink_threshold)[0]
    col_hits = np.where(binary.sum(axis=0) >= ink_threshold)[0]
    if row_hits.size == 0 or col_hits.size == 0:
        return None

    margin = _refinement_int("text_min_margin_px")
    top = max(0, int(row_hits[0]) - margin)
    bottom = min(roi.shape[0], int(row_hits[-1]) + margin + 1)
    left = max(0, int(col_hits[0]) - margin)
    right = min(roi.shape[1], int(col_hits[-1]) + margin + 1)
    if right <= left or bottom <= top:
        return None

    return _clip_bbox([x1 + left, y1 + top, x1 + right, y1 + bottom], image.shape[1], image.shape[0])


def _apply_bbox_refinement(
    target: Dict[str, Any],
    source_bbox: BBox,
    refined_bbox: BBox,
    source: str,
    score: float,
    region_kind: str,
) -> None:
    target["bbox"] = list(refined_bbox)
    target["edit_region"] = {
        "bbox": list(refined_bbox),
        "source_bbox": list(source_bbox),
        "refinement_source": source,
        "region_kind": region_kind,
        "confidence": round(float(score), 4),
        "prioritized": "visual_over_detector" if region_kind == "object" else "visual_over_ocr",
    }
    if region_kind == "object":
        _sync_object_segmentation_to_bbox(target, refined_bbox, source)


def _is_flag_object(obj: Dict[str, Any]) -> bool:
    return is_flag_object_dict(obj)


def _flag_color_tight_bbox(image: np.ndarray, bbox: BBox) -> Optional[BBox]:
    """
    Tighten a loose flag detector box using saturated fabric pixels inside the ROI.
    Helps when grid tiles or CLIP regions are much larger than the visible flag.
    """
    x1, y1, x2, y2 = bbox
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat_threshold = _refinement_int("flag_saturation_threshold")
    value_threshold = _refinement_int("flag_value_min_threshold")
    sat_mask = (hsv[:, :, 1] >= sat_threshold) & (hsv[:, :, 2] >= value_threshold)
    mask = sat_mask.astype(np.uint8) * 255

    min_pixels = _refinement_int("flag_color_min_pixels")
    if int(mask.sum()) < min_pixels:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        mask = edges

    coords = cv2.findNonZero(mask)
    if coords is None:
        return None
    rx, ry, rw, rh = cv2.boundingRect(coords)
    if rw < 4 or rh < 4:
        return None
    pad_ratio = _refinement_float("flag_color_pad_ratio")
    pad_x = max(1, int(rw * pad_ratio))
    pad_y = max(1, int(rh * pad_ratio))
    tight = _clip_bbox(
        [
            x1 + max(0, rx - pad_x),
            y1 + max(0, ry - pad_y),
            x1 + min(roi.shape[1], rx + rw + pad_x),
            y1 + min(roi.shape[0], ry + rh + pad_y),
        ],
        image.shape[1],
        image.shape[0],
    )
    if not tight:
        return None
    source_area = max(1, _bbox_area(bbox))
    tight_area = _bbox_area(tight)
    min_ratio = _refinement_float("flag_color_min_area_ratio")
    if tight_area / source_area < min_ratio:
        return None
    return tight


def _sync_object_segmentation_to_bbox(
    obj: Dict[str, Any],
    bbox: BBox,
    refinement_source: str,
) -> None:
    """Keep Stage 3 polygon constraints aligned with the visually chosen edit box."""
    segmentation = obj.get("segmentation") if isinstance(obj.get("segmentation"), dict) else {}
    existing_polygon = segmentation.get("polygon") if isinstance(segmentation, dict) else None
    min_sam_score = _refinement_float("min_sam_score")
    sam_score = float(segmentation.get("score", 0.0) or 0.0)
    sam_source = str(segmentation.get("source") or "").lower()
    preserve_sam = _refinement_bool("preserve_stage1_sam_polygon")
    if (
        preserve_sam
        and segmentation.get("enabled")
        and isinstance(existing_polygon, list)
        and len(existing_polygon) >= 3
        and (
            refinement_source == "sam_polygon"
            or sam_source == "sam"
            or sam_score >= min_sam_score
        )
    ):
        obj["segmentation"] = {
            **segmentation,
            "enabled": True,
            "source": refinement_source,
            "polygon": existing_polygon,
        }
        return

    x1, y1, x2, y2 = bbox
    rect_polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    obj["segmentation"] = {
        **segmentation,
        "enabled": True,
        "source": refinement_source,
        "polygon": rect_polygon,
    }


def _sync_visual_regions(scene_graph: Dict[str, Any]) -> None:
    objects = scene_graph.get("objects")
    visual_regions = scene_graph.get("visual_regions")
    if not isinstance(objects, list) or not isinstance(visual_regions, list):
        return
    by_id = {
        obj.get("id"): obj
        for obj in objects
        if isinstance(obj, dict) and obj.get("id") is not None
    }
    for region in visual_regions:
        if not isinstance(region, dict):
            continue
        obj = by_id.get(region.get("id"))
        if not obj:
            continue
        bbox = obj.get("bbox")
        if isinstance(bbox, list) and len(bbox) >= 4:
            region["bbox"] = list(bbox)
        edit_region = obj.get("edit_region")
        if isinstance(edit_region, dict):
            region["edit_region"] = dict(edit_region)


def _bbox_from_polygon(polygon: List[Any], width: int, height: int) -> Optional[BBox]:
    xs: List[float] = []
    ys: List[float] = []
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            xs.append(float(point[0]))
            ys.append(float(point[1]))
        except (TypeError, ValueError):
            continue
    if not xs or not ys:
        return None
    clipped = _clip_bbox(
        [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))],
        width,
        height,
    )
    return clipped


def _parse_bbox(bbox: Any) -> Optional[BBox]:
    if not isinstance(bbox, list) or len(bbox) < 4:
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _clip_bbox(bbox: BBox, width: int, height: int) -> Optional[BBox]:
    x1, y1, x2, y2 = bbox
    clipped = [
        max(0, min(x1, width)),
        max(0, min(y1, height)),
        max(0, min(x2, width)),
        max(0, min(y2, height)),
    ]
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None
    return clipped


def _pad_bbox(bbox: BBox, pad_ratio: float, width: int, height: int) -> Optional[BBox]:
    x1, y1, x2, y2 = bbox
    pad_x = int(round((x2 - x1) * pad_ratio))
    pad_y = int(round((y2 - y1) * pad_ratio))
    return _clip_bbox([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], width, height)


def _bbox_area(bbox: BBox) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _compute_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def _bbox_change_is_material(before: BBox, after: BBox, width: int, height: int) -> bool:
    min_delta = _refinement_int("min_bbox_delta_px")
    if (
        abs(before[0] - after[0]) >= min_delta
        or abs(before[1] - after[1]) >= min_delta
        or abs(before[2] - after[2]) >= min_delta
        or abs(before[3] - after[3]) >= min_delta
    ):
        return True
    frame_area = max(1, width * height)
    return abs(_bbox_area(before) - _bbox_area(after)) / frame_area >= _refinement_float(
        "min_area_delta_ratio"
    )


def _overlaps_object_heavily(text_bbox: BBox, object_boxes: List[BBox], iou_threshold: float) -> bool:
    for obj_bbox in object_boxes:
        if _compute_iou(text_bbox, obj_bbox) >= iou_threshold:
            return True
    return False


def _subtract_object_overlap(
    text_bbox: BBox,
    object_boxes: List[BBox],
    width: int,
    height: int,
) -> Optional[BBox]:
    x1, y1, x2, y2 = text_bbox
    tx_center = (x1 + x2) / 2.0
    best: Optional[BBox] = None
    for obj_bbox in object_boxes:
        if _compute_iou(text_bbox, obj_bbox) < _refinement_float("text_overlap_min_iou"):
            continue
        ox1, oy1, ox2, oy2 = obj_bbox
        if tx_center <= ox1:
            candidate = [x1, y1, min(x2, ox1), y2]
        elif tx_center >= ox2:
            candidate = [max(x1, ox2), y1, x2, y2]
        else:
            continue
        candidate = _clip_bbox(candidate, width, height)
        min_w = _refinement_int("text_min_width_px")
        min_h = _refinement_int("text_min_height_px")
        if candidate[2] - candidate[0] < min_w or candidate[3] - candidate[1] < min_h:
            continue
        if best is None or _bbox_area(candidate) < _bbox_area(best):
            best = candidate
    return best
