"""Tests for cross-class NMS, flag-person suppression, and caption-based
flag validation in Stage 1 perception.

These tests exercise the pure-logic functions directly without importing
the full perception pipeline (which requires heavy ML dependencies).
"""
import logging
import pytest


def _bbox_iou(box_a: list, box_b: list) -> float:
    """Copy of perception.main._bbox_iou for testing without ML deps."""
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
    denom = area_a + area_b - inter_area
    return float(inter_area / denom) if denom > 0 else 0.0


def _cross_class_nms(detections: list, iou_threshold: float = 0.50) -> list:
    """Copy of perception.main._cross_class_nms for testing without ML deps."""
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


def _flag_intersect_ratio(flag_bbox, person_bbox):
    """Copy of perception.main._flag_intersect_ratio for testing."""
    fx1, fy1, fx2, fy2 = [float(v) for v in flag_bbox[:4]]
    px1, py1, px2, py2 = [float(v) for v in person_bbox[:4]]
    ix1 = max(fx1, px1)
    iy1 = max(fy1, py1)
    ix2 = min(fx2, px2)
    iy2 = min(fy2, py2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    flag_area = max(0.0, (fx2 - fx1) * (fy2 - fy1))
    return float(inter / flag_area) if flag_area > 0 else 0.0


def _suppress_flags_on_persons(flag_detections, object_detections, logger,
                                iou_threshold=0.40, containment_threshold=0.50):
    """Copy of perception.main._suppress_flags_on_persons for testing."""
    if not flag_detections or not object_detections:
        return flag_detections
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
                "Suppressed false flag '%s' (overlaps detected object)",
                flag.get("label"),
            )
        else:
            kept.append(flag)
    return kept


class TestBboxIou:
    def test_identical_boxes(self):
        assert _bbox_iou([0, 0, 100, 100], [0, 0, 100, 100]) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _bbox_iou([0, 0, 50, 50], [100, 100, 200, 200]) == 0.0

    def test_partial_overlap(self):
        iou = _bbox_iou([0, 0, 100, 100], [50, 50, 150, 150])
        assert 0.1 < iou < 0.3

    def test_empty_box(self):
        assert _bbox_iou([], [0, 0, 100, 100]) == 0.0

    def test_contained_box(self):
        iou = _bbox_iou([25, 25, 75, 75], [0, 0, 100, 100])
        assert 0.2 < iou < 0.3


class TestCrossClassNms:
    def _make_obj(self, bbox, confidence, label="obj", semantic_type=""):
        return {
            "bbox": bbox,
            "confidence": confidence,
            "label": label,
            "class_name": label,
            "semantic_type": semantic_type,
        }

    def test_no_objects(self):
        assert _cross_class_nms([]) == []

    def test_single_object_kept(self):
        objs = [self._make_obj([0, 0, 100, 100], 0.9, "hamburger")]
        result = _cross_class_nms(objs)
        assert len(result) == 1
        assert result[0]["label"] == "hamburger"

    def test_non_overlapping_all_kept(self):
        objs = [
            self._make_obj([0, 0, 50, 50], 0.9, "hamburger"),
            self._make_obj([200, 200, 300, 300], 0.8, "bowl"),
            self._make_obj([400, 400, 500, 500], 0.7, "plate"),
        ]
        result = _cross_class_nms(objs)
        assert len(result) == 3

    def test_overlapping_same_class_suppressed(self):
        objs = [
            self._make_obj([0, 0, 100, 100], 0.95, "hamburger"),
            self._make_obj([10, 10, 110, 110], 0.85, "hamburger"),
        ]
        result = _cross_class_nms(objs, iou_threshold=0.5)
        assert len(result) == 1
        assert result[0]["confidence"] == 0.95

    def test_overlapping_different_class_suppressed(self):
        objs = [
            self._make_obj([0, 0, 100, 100], 0.95, "hamburger"),
            self._make_obj([5, 5, 95, 95], 0.60, "cheeseburger"),
        ]
        result = _cross_class_nms(objs, iou_threshold=0.5)
        assert len(result) == 1
        assert result[0]["label"] == "hamburger"

    def test_keeps_highest_confidence(self):
        objs = [
            self._make_obj([0, 0, 100, 100], 0.60, "low_conf"),
            self._make_obj([5, 5, 95, 95], 0.95, "high_conf"),
        ]
        result = _cross_class_nms(objs, iou_threshold=0.5)
        assert len(result) == 1
        assert result[0]["label"] == "high_conf"

    def test_flags_excluded_from_suppression(self):
        objs = [
            self._make_obj([0, 0, 100, 100], 0.95, "hamburger"),
            self._make_obj([5, 5, 95, 95], 0.80, "US Flag", semantic_type="flag"),
        ]
        result = _cross_class_nms(objs, iou_threshold=0.5)
        assert len(result) == 2
        labels = {r["label"] for r in result}
        assert "US Flag" in labels
        assert "hamburger" in labels

    def test_realistic_burger_image_dedup(self):
        """Simulate the real issue: many overlapping hamburger detections."""
        objs = [
            self._make_obj([100, 100, 500, 500], 0.95, "hamburger"),
            self._make_obj([110, 110, 490, 490], 0.88, "hamburger"),
            self._make_obj([105, 105, 495, 495], 0.84, "cheeseburger"),
            self._make_obj([120, 120, 480, 480], 0.60, "hamburger_bun"),
            self._make_obj([700, 700, 900, 900], 0.80, "bowl_soup"),
            self._make_obj([710, 710, 890, 890], 0.65, "bowl_chips"),
        ]
        result = _cross_class_nms(objs, iou_threshold=0.5)
        assert len(result) == 2
        labels = {r["label"] for r in result}
        assert "hamburger" in labels
        assert "bowl_soup" in labels

    def test_object_without_bbox_kept(self):
        objs = [
            {"label": "no_bbox", "confidence": 0.5},
            self._make_obj([0, 0, 100, 100], 0.9, "with_bbox"),
        ]
        result = _cross_class_nms(objs)
        assert len(result) == 2


class TestSuppressFlagsOnPersons:
    """Tests for flag-person overlap suppression."""

    _logger = logging.getLogger("test_flag_suppress")

    def _person(self, bbox, conf=0.8):
        return {"bbox": bbox, "confidence": conf, "label": "person", "class_name": "person"}

    def _flag(self, bbox, label="Japan Flag", conf=0.7):
        return {"bbox": bbox, "confidence": conf, "label": label, "country": "Japan",
                "flag_presence_score": conf, "country_score": conf, "source": "grid"}

    def test_flag_overlapping_person_suppressed(self):
        """Flag with same bbox as person should be removed."""
        objects = [self._person([100, 100, 500, 800])]
        flags = [self._flag([100, 100, 500, 800])]
        result = _suppress_flags_on_persons(flags, objects, self._logger)
        assert len(result) == 0

    def test_flag_not_overlapping_person_kept(self):
        """Flag with independent bbox should survive."""
        objects = [self._person([100, 100, 300, 400])]
        flags = [self._flag([600, 600, 800, 800])]
        result = _suppress_flags_on_persons(flags, objects, self._logger)
        assert len(result) == 1

    def test_kimono_scenario(self):
        """Simulates the real bug: all 3 false flags on 2 women in kimonos.

        Japan Flag has identical bbox to Person2 (IoU=1.0).
        Nigeria Flag has 62% area inside Person1 (containment check).
        Thailand Flag has 100% area inside Person1 (containment check).
        All three should be suppressed.
        """
        objects = [
            self._person([142, 76, 613, 796]),
            self._person([565, 77, 1069, 798]),
        ]
        flags = [
            self._flag([565, 77, 1069, 798], "Japan Flag"),
            self._flag([302, 0, 604, 202], "Nigeria Flag"),
            self._flag([302, 404, 604, 606], "Thailand Flag"),
        ]
        result = _suppress_flags_on_persons(flags, objects, self._logger)
        assert len(result) == 0

    def test_empty_flags(self):
        objects = [self._person([0, 0, 100, 100])]
        result = _suppress_flags_on_persons([], objects, self._logger)
        assert result == []

    def test_empty_objects(self):
        flags = [self._flag([0, 0, 100, 100])]
        result = _suppress_flags_on_persons(flags, [], self._logger)
        assert len(result) == 1

    def test_flag_with_partial_overlap_suppressed(self):
        objects = [self._person([0, 0, 200, 200])]
        flags = [self._flag([50, 50, 250, 250])]
        result = _suppress_flags_on_persons(flags, objects, self._logger, iou_threshold=0.20)
        assert len(result) == 0

    def test_small_flag_inside_large_person_suppressed(self):
        """Flag fully contained within a large person bbox (low IoU, high containment)."""
        objects = [self._person([0, 0, 1000, 1000])]
        flags = [self._flag([300, 300, 500, 500])]
        result = _suppress_flags_on_persons(flags, objects, self._logger, iou_threshold=0.90)
        assert len(result) == 0

    def test_flag_far_from_persons_kept(self):
        """Flag in an empty region (no person overlap) should survive."""
        objects = [self._person([0, 0, 200, 200])]
        flags = [self._flag([800, 800, 1000, 1000])]
        result = _suppress_flags_on_persons(flags, objects, self._logger)
        assert len(result) == 1


_FLAG_CAPTION_KEYWORDS = frozenset({
    "flag", "flags", "banner", "banners", "emblem", "pennant",
    "ensign", "national", "patriotic", "stripes",
})


def _validate_flags_by_caption(bounding_boxes, object_captions, logger):
    """Copy of perception.main._validate_flags_by_caption for testing."""
    keep_indices = []
    for idx, bbox_entry in enumerate(bounding_boxes):
        if bbox_entry.get("detector_backend") != "clip_flag_detector":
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
        if tokens & _FLAG_CAPTION_KEYWORDS:
            keep_indices.append(idx)
        else:
            logger.info("Suppressed flag '%s'", bbox_entry.get("label", "?"))
    return keep_indices


class TestValidateFlagsByCaption:
    """Tests for caption-based dynamic flag validation."""

    _logger = logging.getLogger("test_caption_validate")

    def _flag_bbox(self, bbox, label="South Korea Flag"):
        return {
            "bbox": bbox, "label": label, "confidence": 0.57,
            "detector_backend": "clip_flag_detector",
            "semantic_type": "flag",
        }

    def _obj_bbox(self, bbox, label="person"):
        return {
            "bbox": bbox, "label": label, "confidence": 0.9,
            "detector_backend": "owlv2",
            "semantic_type": "object",
        }

    def _caption(self, text):
        return {"caption": text, "caption_candidates": [{"caption": text}]}

    def test_building_caption_suppresses_flag(self):
        """Flag on a building roof should be suppressed -- caption says 'building'."""
        bboxes = [self._flag_bbox([100, 100, 300, 300])]
        captions = [self._caption("arafed roof of a building with a clock on it")]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert len(kept) == 0

    def test_sky_caption_suppresses_flag(self):
        """Flag on sky region should be suppressed -- no flag keywords."""
        bboxes = [self._flag_bbox([500, 0, 800, 200])]
        captions = [self._caption("araffe flying through the air at sunset")]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert len(kept) == 0

    def test_real_flag_caption_keeps_flag(self):
        """Caption mentioning 'flag' should keep the detection."""
        bboxes = [self._flag_bbox([200, 200, 400, 350], "India Flag")]
        captions = [self._caption("a national flag waving in the wind")]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert kept == [0]

    def test_banner_caption_keeps_flag(self):
        """Caption mentioning 'banner' should keep the detection."""
        bboxes = [self._flag_bbox([0, 0, 100, 100], "Japan Flag")]
        captions = [self._caption("a patriotic banner hanging on a pole")]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert kept == [0]

    def test_non_flag_objects_always_kept(self):
        """Objects from non-flag detectors are never filtered."""
        bboxes = [self._obj_bbox([0, 0, 100, 100], "hamburger")]
        captions = [self._caption("a delicious hamburger")]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert kept == [0]

    def test_mixed_scene_architecture_and_real_flag(self):
        """Only false-flag is removed; real flag and regular objects survive."""
        bboxes = [
            self._obj_bbox([0, 0, 200, 200], "pagoda"),
            self._flag_bbox([200, 100, 400, 300], "South Korea Flag"),
            self._flag_bbox([600, 50, 700, 120], "India Flag"),
        ]
        captions = [
            self._caption("a traditional pagoda building"),
            self._caption("arafed roof of a building at dusk"),
            self._caption("the national flag of india"),
        ]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert kept == [0, 2]

    def test_candidate_captions_checked(self):
        """Even if main caption misses, candidate captions are checked."""
        bboxes = [self._flag_bbox([0, 0, 100, 100])]
        captions = [{
            "caption": "colorful cloth on a pole",
            "caption_candidates": [
                {"caption": "colorful cloth on a pole"},
                {"caption": "a small flag on the building"},
            ],
        }]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert kept == [0]

    def test_empty_caption_suppresses_flag(self):
        """No caption data means no corroboration -- suppress."""
        bboxes = [self._flag_bbox([0, 0, 100, 100])]
        captions = [{}]
        kept = _validate_flags_by_caption(bboxes, captions, self._logger)
        assert len(kept) == 0
