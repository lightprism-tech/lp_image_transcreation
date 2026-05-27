from typing import Any, Dict, List, Set

from perception.config.loader import settings


def _infographic_cfg() -> Dict[str, Any]:
    cfg = getattr(settings, "INFOGRAPHIC_CONFIG", None)
    return cfg if isinstance(cfg, dict) else {}


def _text_calibration_cfg() -> Dict[str, Any]:
    cfg = getattr(settings, "TEXT_CALIBRATION_CONFIG", None)
    return cfg if isinstance(cfg, dict) else {}


def _infographic_image_types() -> Set[str]:
    types = _infographic_cfg().get("image_types") or []
    return {str(t).strip().lower() for t in types if str(t).strip()}


def _infographic_icon_labels() -> Set[str]:
    labels = _infographic_cfg().get("icon_labels") or []
    return {str(t).strip().lower() for t in labels if str(t).strip()}


def bbox_iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    denom = area_a + area_b - inter
    return 0.0 if denom <= 0 else inter / denom


def calibrate_text_region_confidence(text_boxes: List[Dict[str, Any]], extracted_text: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cal_cfg = _text_calibration_cfg()
    weight_base = float(cal_cfg.get("weight_base", 0.35))
    weight_iou = float(cal_cfg.get("weight_iou", 0.35))
    weight_ocr = float(cal_cfg.get("weight_ocr", 0.30))
    min_conf = float(cal_cfg.get("min_confidence", 0.05))
    default_base = float(cal_cfg.get("base_confidence", 0.5))
    calibrated = []
    for region in text_boxes or []:
        bbox = region.get("bbox") or []
        if len(bbox) < 4:
            continue
        best_iou = 0.0
        best_ocr_conf = 0.0
        for rec in extracted_text or []:
            rb = rec.get("bbox") or []
            if len(rb) < 4:
                continue
            iou = bbox_iou(bbox, rb)
            if iou > best_iou:
                best_iou = iou
                best_ocr_conf = float(rec.get("confidence", 0.0) or 0.0)
        base = float(region.get("confidence", default_base) or default_base)
        calibrated_conf = max(
            min_conf,
            min(1.0, weight_base * base + weight_iou * best_iou + weight_ocr * best_ocr_conf),
        )
        out = dict(region)
        out["confidence"] = calibrated_conf
        out["calibration"] = {"best_iou": best_iou, "best_ocr_confidence": best_ocr_conf}
        calibrated.append(out)
    return calibrated


def compute_infographic_analysis(
    image_type: Dict[str, Any], bounding_boxes: List[Dict[str, Any]], extracted_text: List[Dict[str, Any]]
) -> Dict[str, Any]:
    inf_cfg = _infographic_cfg()
    image_label = (image_type or {}).get("type", "")
    is_infographic_like = image_label in _infographic_image_types()
    if not is_infographic_like:
        return {"enabled": False}
    icon_area_threshold = float(inf_cfg.get("icon_area_threshold", 8000))
    icon_labels = _infographic_icon_labels()
    icons = []
    for obj in bounding_boxes or []:
        bbox = obj.get("bbox") or []
        if len(bbox) < 4:
            continue
        w = max(0.0, float(bbox[2]) - float(bbox[0]))
        h = max(0.0, float(bbox[3]) - float(bbox[1]))
        area = w * h
        if area <= 0:
            continue
        label = (obj.get("class_name") or "").lower()
        if area < icon_area_threshold or label in icon_labels:
            icons.append(obj)
    text_count = len(extracted_text or [])
    min_icons = int(inf_cfg.get("semantic_focus_min_icons", 2))
    min_text = int(inf_cfg.get("semantic_focus_min_text", 3))
    return {
        "enabled": True,
        "mode": "infographic",
        "icon_cluster_count": len(icons),
        "text_region_count": text_count,
        "semantic_focus": (
            "icon_clusters_and_text"
            if (len(icons) > min_icons and text_count > min_text)
            else "mixed"
        ),
    }
