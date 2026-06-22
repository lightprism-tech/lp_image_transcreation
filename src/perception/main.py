"""
Main pipeline for Stage-1 Perception
Orchestrates the complete workflow from image loading to JSON output
"""

import argparse
from pathlib import Path

from perception.config import settings
from perception.config.policy_config import (
    cfg_float,
    cfg_int,
    cfg_list,
    cfg_str,
    flag_detector_cfg,
    nested_cfg,
    pipeline_cfg,
    sam_bbox_sync_cfg,
)
from perception.utils.image_loader import load_image
from perception.utils.logger import setup_logger
from perception.utils.drawing_utils import DebugVisualizer
from perception.detectors.object_detector import ObjectDetector
from perception.detectors.text_detector import TextDetector
from perception.detectors.image_type_classifier import ImageTypeClassifier
from perception.detectors.face_detector import FaceDetector
from perception.detectors.flag_detector import FlagDetector
from perception.segmentation.sam_segmenter import SAMSegmenter
from perception.understanding.object_captioner import ObjectCaptioner
from perception.understanding.attribute_extractor import AttributeExtractor
from perception.understanding.scene_summarizer import SceneSummarizer
from perception.understanding.blip_model_manager import BLIPModelManager
from perception.understanding.icon_semantic_analyzer import IconSemanticAnalyzer
from perception.ocr.ocr_engine import OCREngine
from perception.ocr.text_postprocess import TextPostProcessor
from perception.builders.scene_json_builder import SceneJSONBuilder
from perception.utils.infographic import calibrate_text_region_confidence, compute_infographic_analysis
from perception.utils.segmentation_bbox import sync_objects_bbox_from_segmentation


def _bbox_iou(box_a: list, box_b: list) -> float:
    """Compute IoU for two [x1, y1, x2, y2] boxes."""
    if len(box_a) < 4 or len(box_b) < 4:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    denom = (area_a + area_b - inter_area)
    return float(inter_area / denom) if denom > 0 else 0.0


def _cross_class_nms(
    detections: list,
    iou_threshold: float | None = None,
) -> list:
    """
    Class-agnostic NMS: remove overlapping detections regardless of class name.

    Sorts by confidence descending, then greedily keeps detections whose bbox
    does not overlap any already-kept detection above ``iou_threshold``.
    Flags (semantic_type == "flag") are excluded from suppression since they
    have their own deduplication.
    """
    if iou_threshold is None:
        iou_threshold = cfg_float(pipeline_cfg(), "cross_class_nms_iou")
    flags = [d for d in detections if str(d.get("semantic_type", "")).lower() == "flag"]
    non_flags = [d for d in detections if str(d.get("semantic_type", "")).lower() != "flag"]
    sorted_dets = sorted(non_flags, key=lambda d: float(d.get("confidence", 0)), reverse=True)
    kept: list = []
    for det in sorted_dets:
        bbox = det.get("bbox", [])
        if len(bbox) < 4:
            kept.append(det)
            continue
        suppressed = False
        for existing in kept:
            ex_bbox = existing.get("bbox", [])
            if len(ex_bbox) < 4:
                continue
            if _bbox_iou(bbox, ex_bbox) >= iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(det)
    return kept + flags


def _flag_intersect_ratio(flag_bbox: list, person_bbox: list) -> float:
    """Fraction of the flag bbox area that falls inside a person bbox."""
    fx1, fy1, fx2, fy2 = [float(v) for v in flag_bbox[:4]]
    px1, py1, px2, py2 = [float(v) for v in person_bbox[:4]]
    ix1 = max(fx1, px1)
    iy1 = max(fy1, py1)
    ix2 = min(fx2, px2)
    iy2 = min(fy2, py2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    flag_area = max(0.0, (fx2 - fx1) * (fy2 - fy1))
    return float(inter / flag_area) if flag_area > 0 else 0.0


def _suppress_flags_on_persons(
    flag_detections: list,
    object_detections: list,
    logger,
    iou_threshold: float | None = None,
    containment_threshold: float | None = None,
) -> list:
    """
    Remove flag detections whose bbox heavily overlaps a detected person/object.

    Colorful clothing patterns (e.g. kimonos) can fool CLIP flag detection.
    Thresholds come from pipeline.flag_on_person in settings.yaml.
    A flag is suppressed if:
    - Its bbox IoU with any object bbox exceeds ``iou_threshold``, OR
    - More than ``containment_threshold`` of its area falls inside any object bbox
      (catches grid-scan false flags that are *within* a person but have low IoU
      because the person bbox is much larger).
    """
    if not flag_detections or not object_detections:
        return flag_detections
    flag_cfg = nested_cfg(pipeline_cfg(), "flag_on_person")
    if iou_threshold is None:
        iou_threshold = cfg_float(flag_cfg, "iou_threshold")
    if containment_threshold is None:
        containment_threshold = cfg_float(flag_cfg, "containment_threshold")
    person_bboxes = []
    for obj in object_detections:
        bbox = obj.get("bbox", [])
        if len(bbox) < 4:
            continue
        if str(obj.get("semantic_type", "")).lower() == "flag":
            continue
        person_bboxes.append(bbox)
    if not person_bboxes:
        return flag_detections
    kept = []
    for flag in flag_detections:
        fbbox = flag.get("bbox", [])
        if len(fbbox) < 4:
            kept.append(flag)
            continue
        is_on_person = any(
            _bbox_iou(fbbox, pb) >= iou_threshold
            or _flag_intersect_ratio(fbbox, pb) >= containment_threshold
            for pb in person_bboxes
        )
        if is_on_person:
            logger.info(
                "Suppressed false flag '%s' (overlaps detected object, likely clothing pattern)",
                flag.get("label"),
            )
        else:
            kept.append(flag)
    return kept


def _flag_caption_keywords() -> frozenset:
    validation_cfg = nested_cfg(pipeline_cfg(), "flag_caption_validation")
    return frozenset(
        str(word).strip().lower()
        for word in cfg_list(validation_cfg, "keywords")
        if str(word).strip()
    )


def _validate_flags_by_caption(
    bounding_boxes: list,
    object_captions: list,
    logger,
) -> list:
    """
    Return indices of bounding boxes to KEEP after cross-validating
    flag detections against BLIP captions.

    For each object from clip_flag_detector, check whether any of its
    BLIP captions mention flag-related terms.  If no caption corroborates
    the flag hypothesis, the detection is almost certainly a false positive
    (e.g. a building roof, sky gradient, or clothing pattern) and is removed.

    This is scene-agnostic: it works for landscapes, architecture, people, etc.
    """
    validation_cfg = nested_cfg(pipeline_cfg(), "flag_caption_validation")
    log_preview_chars = cfg_int(validation_cfg, "log_preview_chars")
    flag_keywords = _flag_caption_keywords()
    keep_indices: list = []
    for idx, bbox_entry in enumerate(bounding_boxes):
        if bbox_entry.get("detector_backend") != cfg_str(flag_detector_cfg(), "detector_backend"):
            keep_indices.append(idx)
            continue
        caption_obj = object_captions[idx] if idx < len(object_captions) else {}
        all_text_parts = []
        if isinstance(caption_obj, dict):
            main_cap = caption_obj.get("caption", "")
            if main_cap:
                all_text_parts.append(main_cap)
            for cand in caption_obj.get("caption_candidates", []):
                if isinstance(cand, dict) and cand.get("caption"):
                    all_text_parts.append(cand["caption"])
        combined = " ".join(all_text_parts).lower()
        tokens = set(combined.split())
        if tokens & flag_keywords:
            keep_indices.append(idx)
        else:
            logger.info(
                "Caption cross-check: suppressed flag '%s' "
                "(BLIP saw '%s', no flag-related terms)",
                bbox_entry.get("label", "?"),
                combined[:log_preview_chars],
            )
    return keep_indices


def _build_object_text_links(
    objects: list,
    extracted_text: list,
    min_iou: float | None = None,
) -> list:
    if min_iou is None:
        min_iou = float(settings.OBJECT_TEXT_LINK_MIN_IOU)
    """Link OCR regions to most-overlapping detected object."""
    links = []
    for t_idx, text_item in enumerate(extracted_text or []):
        t_bbox = text_item.get("bbox", [])
        best_obj_idx = -1
        best_iou = 0.0
        for o_idx, obj in enumerate(objects or []):
            o_bbox = obj.get("bbox", [])
            iou = _bbox_iou(t_bbox, o_bbox)
            if iou > best_iou:
                best_iou = iou
                best_obj_idx = o_idx
        links.append(
            {
                "text_index": t_idx,
                "object_index": best_obj_idx if best_iou >= min_iou else -1,
                "overlap_iou": round(best_iou, 4),
            }
        )
    return links


def _build_quality_summary(
    objects: list,
    faces: list,
    text_regions: list,
    extracted_text: list,
    object_text_links: list,
    sam_status: dict,
) -> dict:
    """Build scene-level quality and readiness summary."""
    object_scores = [float(o.get("confidence", 0.0)) for o in (objects or [])]
    text_scores = [float(t.get("confidence", 0.0)) for t in (text_regions or [])]
    ocr_scores = [float(t.get("confidence", 0.0)) for t in (extracted_text or [])]
    linked_text_count = sum(1 for l in (object_text_links or []) if int(l.get("object_index", -1)) >= 0)
    segmented_count = sum(
        1
        for o in (objects or [])
        if bool((o.get("segmentation") or {}).get("enabled", False))
    )
    return {
        "object_count": len(objects or []),
        "face_count": len(faces or []),
        "text_region_count": len(text_regions or []),
        "ocr_text_count": len(extracted_text or []),
        "linked_text_count": linked_text_count,
        "object_avg_confidence": round(sum(object_scores) / len(object_scores), 4) if object_scores else 0.0,
        "text_region_avg_confidence": round(sum(text_scores) / len(text_scores), 4) if text_scores else 0.0,
        "ocr_avg_confidence": round(sum(ocr_scores) / len(ocr_scores), 4) if ocr_scores else 0.0,
        "sam_enabled": bool((sam_status or {}).get("enabled", False)),
        "sam_available": bool((sam_status or {}).get("available", False)),
        "sam_reason": str((sam_status or {}).get("reason", "")),
        "sam_segmented_object_count": segmented_count,
    }


def _run_model_warmup(
    object_detector: ObjectDetector,
    blip_manager: BLIPModelManager,
    ocr_engine: OCREngine,
    sam_segmenter: SAMSegmenter,
    face_detector: FaceDetector = None,
) -> None:
    """Run small warmup passes to reduce first-inference latency spikes."""
    object_detector.warmup()
    blip_manager.warmup()
    ocr_engine.warmup()
    sam_segmenter.warmup()
    if face_detector is not None:
        face_detector.warmup()


def main(image_path: str, output_path: str = None):
    """
    Run the complete Stage-1 Perception pipeline

    Workflow:
    1. Load image
    2. Detection: objects, text, image type
    3. Understanding: captions, attributes, scene description
    4. OCR: text extraction
    5. Build final JSON output
    """
    logger = setup_logger()
    logger.info(f"Starting Stage-1 Perception pipeline for: {image_path}")

    # Step 1: Load image
    logger.info("Step 1: Loading image...")
    image = load_image(image_path)

    # Step 2: Context-first analysis for model-driven detection
    logger.info("Step 2: Building image context...")
    text_detector = TextDetector()
    image_classifier = ImageTypeClassifier()
    face_detector = FaceDetector() if settings.ENABLE_FACE_DETECTION else None
    ocr_engine = OCREngine()
    sam_segmenter = SAMSegmenter()
    blip_manager = BLIPModelManager()
    scene_summarizer = SceneSummarizer()

    text_boxes = text_detector.detect(image)
    image_type = image_classifier.classify(image)
    faces = face_detector.detect(image) if face_detector is not None else []
    logger.info("Step 2.5: Extracting text for OCR-first context...")
    text_postprocessor = TextPostProcessor()
    extracted_text = ocr_engine.extract(image, text_boxes)
    text_boxes = calibrate_text_region_confidence(text_boxes, extracted_text)
    typography = (
        text_postprocessor.summarize_styles(extracted_text)
        if settings.ENABLE_TYPOGRAPHY_SUMMARY
        else {}
    )
    scene_description = scene_summarizer.summarize(
        image,
        image_type=image_type,
        extracted_text=extracted_text,
    )

    object_detector = ObjectDetector(
        context={
            "image_type": image_type,
            "scene": scene_description,
            "extracted_text": extracted_text,
        }
    )

    if settings.ENABLE_MODEL_WARMUP:
        logger.info("Step 2.6: Running model warmup...")
        _run_model_warmup(
            object_detector=object_detector,
            blip_manager=blip_manager,
            ocr_engine=ocr_engine,
            sam_segmenter=sam_segmenter,
            face_detector=face_detector,
        )

    detector_bundle = object_detector.detect_with_debug(image)
    bounding_boxes = detector_bundle.get("final", [])
    detector_views = detector_bundle.get("debug_views", {})
    sam_status = sam_segmenter.get_status()
    logger.info(
        "SAM status: enabled=%s available=%s reason=%s model_type=%s checkpoint=%s",
        sam_status.get("enabled"),
        sam_status.get("available"),
        sam_status.get("reason"),
        sam_status.get("model_type"),
        sam_status.get("checkpoint_path"),
    )
    segmentations = sam_segmenter.segment(image, bounding_boxes)
    for idx, segmentation in enumerate(segmentations):
        if 0 <= idx < len(bounding_boxes):
            bounding_boxes[idx]["segmentation"] = segmentation

    img_h, img_w = image.shape[:2]
    sam_sync_policy = sam_bbox_sync_cfg()
    sam_synced = sync_objects_bbox_from_segmentation(
        bounding_boxes,
        image_width=img_w,
        image_height=img_h,
        policy=sam_sync_policy,
    )
    if sam_synced:
        logger.info(
            "  - SAM bbox sync updated %d object boxes (coverage=%s)",
            sam_synced,
            cfg_str(sam_sync_policy, "coverage_mode"),
        )

    # Step 2.7: Flag detection (CLIP zero-shot)
    flag_detections = []
    if settings.ENABLE_FLAG_DETECTION:
        logger.info("Step 2.7: Running flag detection...")
        flag_detector = FlagDetector(model_name=settings.CLIP_MODEL_NAME)
        flag_detections = flag_detector.detect(image, bounding_boxes)
        flag_detections = _suppress_flags_on_persons(flag_detections, bounding_boxes, logger)
        for flag in flag_detections:
            next_id = len(bounding_boxes)
            bounding_boxes.append({
                "bbox": flag["bbox"],
                "class_name": flag["label"],
                "label": flag["label"],
                "original_class_name": flag["label"],
                "detector_label": "flag",
                "detector_backend": cfg_str(flag_detector_cfg(), "detector_backend"),
                "confidence": flag["confidence"],
                "fused_confidence": flag["confidence"],
                "quality_flags": [],
                "semantic_type": "flag",
                "semantic_score": flag["flag_presence_score"],
                "icon_cluster_id": -1,
                "flag_metadata": {
                    "country": flag["country"],
                    "country_score": flag["country_score"],
                    "source": flag["source"],
                },
            })
        logger.info("  - Detected %d flags", len(flag_detections))

    pre_nms_count = len(bounding_boxes)
    bounding_boxes = _cross_class_nms(bounding_boxes)
    if pre_nms_count != len(bounding_boxes):
        logger.info(
            "  - Cross-class NMS: %d -> %d objects (removed %d overlapping)",
            pre_nms_count,
            len(bounding_boxes),
            pre_nms_count - len(bounding_boxes),
        )

    logger.info(f"  - Detected {len(bounding_boxes)} objects (after NMS)")
    logger.info(f"  - Detected {len(faces)} faces")
    logger.info(f"  - Detected {len(text_boxes)} text regions")
    logger.info(f"  - Image type: {image_type}")

    # Step 3: Region understanding
    logger.info("Step 3: Understanding scene...")
    object_captioner = ObjectCaptioner()
    attribute_extractor = AttributeExtractor()
    icon_analyzer = IconSemanticAnalyzer(model_name=settings.CLIP_MODEL_NAME)

    object_captions = object_captioner.caption(image, bounding_boxes)

    keep_indices = _validate_flags_by_caption(bounding_boxes, object_captions, logger)
    if len(keep_indices) < len(bounding_boxes):
        bounding_boxes = [bounding_boxes[i] for i in keep_indices]
        object_captions = [object_captions[i] for i in keep_indices if i < len(object_captions)]

    object_attributes = attribute_extractor.extract(image, bounding_boxes, object_captions)
    icon_semantics = icon_analyzer.analyze(image, bounding_boxes, image_type)
    for entry in icon_semantics.get("objects", []):
        idx = entry.get("object_index")
        if isinstance(idx, int) and 0 <= idx < len(bounding_boxes):
            bounding_boxes[idx]["semantic_type"] = entry.get("semantic_type")
            bounding_boxes[idx]["semantic_score"] = entry.get("semantic_score")
            bounding_boxes[idx]["icon_cluster_id"] = entry.get("icon_cluster_id", -1)

    object_text_links = _build_object_text_links(
        bounding_boxes,
        extracted_text,
        min_iou=float(settings.OBJECT_TEXT_LINK_MIN_IOU),
    )
    quality_summary = _build_quality_summary(
        objects=bounding_boxes,
        faces=faces,
        text_regions=text_boxes,
        extracted_text=extracted_text,
        object_text_links=object_text_links,
        sam_status=sam_status,
    )
    quality_summary["flag_count"] = len(flag_detections)
    infographic_analysis = compute_infographic_analysis(image_type, bounding_boxes, extracted_text)
    infographic_analysis["icon_cluster_count"] = max(
        int(infographic_analysis.get("icon_cluster_count", 0) or 0),
        int(icon_semantics.get("cluster_count", 0) or 0),
    )

    # Step 4.5: Save debug visualization with bounding boxes
    if settings.SAVE_DEBUG_IMAGES:
        logger.info("Step 4.5: Saving debug visualization...")
        visualizer = DebugVisualizer()
        image_name = Path(image_path).stem
        visualizer.visualize_pipeline_results(
            image=image,
            objects=bounding_boxes,
            text_regions=text_boxes,
            image_name=image_name,
            detector_views=detector_views,
        )
        logger.info(f"  - Debug images saved to: {settings.DEBUG_IMAGES_DIR}")

    # Step 5: Build final JSON
    logger.info("Step 5: Building structured JSON...")
    json_builder = SceneJSONBuilder()
    scene_json = json_builder.build(
        image_path=image_path,
        image_type=image_type,
        bounding_boxes=bounding_boxes,
        text_boxes=text_boxes,
        object_captions=object_captions,
        object_attributes=object_attributes,
        scene_description=scene_description,
        extracted_text=extracted_text,
        faces=faces,
        typography=typography,
        object_text_links=object_text_links,
        quality_summary=quality_summary,
        infographic_analysis=infographic_analysis,
        image_shape=image.shape,
    )

    # Save output
    if output_path:
        json_builder.save(scene_json, output_path)
        logger.info(f"Pipeline complete! Output saved to: {output_path}")
    else:
        logger.info("Pipeline complete! No output path specified - returning scene_json only")

    return scene_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage-1 Perception Pipeline")
    parser.add_argument("image_path", type=str, help="Path to input image")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")

    args = parser.parse_args()
    main(args.image_path, args.output)
