"""Tests for Stage 2 NMS deduplication and IoU computation."""
import pytest
from src.reasoning.engine import _nms_dedup_objects, _compute_iou


class TestComputeIou:
    def test_identical(self):
        assert _compute_iou([0, 0, 100, 100], [0, 0, 100, 100]) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _compute_iou([0, 0, 50, 50], [200, 200, 300, 300]) == 0.0

    def test_partial(self):
        iou = _compute_iou([0, 0, 100, 100], [50, 50, 150, 150])
        assert 0.1 < iou < 0.3

    def test_contained(self):
        iou = _compute_iou([20, 20, 80, 80], [0, 0, 100, 100])
        assert 0.25 < iou < 0.45


class TestNmsDedupObjects:
    def _obj(self, bbox, conf, label="obj"):
        return {"bbox": bbox, "confidence": conf, "label": label, "class_name": label}

    def test_empty_list(self):
        assert _nms_dedup_objects([]) == []

    def test_single_object(self):
        result = _nms_dedup_objects([self._obj([0, 0, 100, 100], 0.9)])
        assert len(result) == 1

    def test_non_overlapping_kept(self):
        objs = [
            self._obj([0, 0, 50, 50], 0.9),
            self._obj([200, 200, 300, 300], 0.8),
        ]
        assert len(_nms_dedup_objects(objs)) == 2

    def test_overlapping_suppressed(self):
        objs = [
            self._obj([0, 0, 100, 100], 0.95, "hamburger"),
            self._obj([5, 5, 95, 95], 0.60, "cheeseburger"),
        ]
        result = _nms_dedup_objects(objs, iou_threshold=0.45)
        assert len(result) == 1
        assert result[0]["label"] == "hamburger"

    def test_high_threshold_keeps_more(self):
        objs = [
            self._obj([0, 0, 100, 100], 0.95),
            self._obj([30, 30, 130, 130], 0.60),
        ]
        result = _nms_dedup_objects(objs, iou_threshold=0.9)
        assert len(result) == 2

    def test_no_bbox_kept(self):
        objs = [
            {"label": "text_region", "confidence": 0.5},
            self._obj([0, 0, 100, 100], 0.9),
        ]
        result = _nms_dedup_objects(objs, iou_threshold=0.45)
        assert len(result) == 2

    def test_many_overlapping_same_region(self):
        """Simulates the hamburger image issue: 8 detections on same region."""
        objs = [
            self._obj([100, 100, 500, 500], 0.95, "hamburger"),
            self._obj([110, 110, 490, 490], 0.88, "hamburger"),
            self._obj([105, 105, 495, 495], 0.84, "cheeseburger"),
            self._obj([120, 120, 480, 480], 0.60, "hamburger_bun"),
            self._obj([115, 115, 485, 485], 0.55, "sandwich"),
            self._obj([108, 108, 492, 492], 0.50, "hamburger"),
            self._obj([112, 112, 488, 488], 0.45, "hamburger"),
            self._obj([118, 118, 482, 482], 0.40, "hamburger_corn"),
        ]
        result = _nms_dedup_objects(objs, iou_threshold=0.45)
        assert len(result) == 1
        assert result[0]["confidence"] == 0.95

    def test_flag_does_not_suppress_person(self):
        """Flag with higher conf at same bbox must NOT suppress person."""
        person = self._obj([100, 100, 500, 800], 0.69, "woman_kimono")
        flag = {"bbox": [100, 100, 500, 800], "confidence": 0.81,
                "label": "Japan Flag", "class_name": "Japan Flag",
                "semantic_type": "flag"}
        result = _nms_dedup_objects([person, flag], iou_threshold=0.45)
        labels = {r["label"] for r in result}
        assert "woman_kimono" in labels

    def test_flag_suppressed_by_person(self):
        """Flag at same bbox as higher-conf person should be suppressed."""
        person = self._obj([100, 100, 500, 800], 0.90, "woman_kimono")
        flag = {"bbox": [100, 100, 500, 800], "confidence": 0.70,
                "label": "Japan Flag", "class_name": "Japan Flag",
                "semantic_type": "flag"}
        result = _nms_dedup_objects([person, flag], iou_threshold=0.45)
        assert len(result) == 1
        assert result[0]["label"] == "woman_kimono"

    def test_kimono_false_flag_scenario(self):
        """Simulates the kimono image bug: false flags suppressed, persons kept."""
        objs = [
            self._obj([142, 76, 613, 796], 0.90, "woman_kimono"),
            self._obj([565, 77, 1069, 798], 0.69, "araffe_woman_kimono"),
            {"bbox": [565, 77, 1069, 798], "confidence": 0.81,
             "label": "Japan Flag", "semantic_type": "flag", "class_name": "Japan Flag"},
            {"bbox": [302, 0, 604, 202], "confidence": 0.82,
             "label": "Nigeria Flag", "semantic_type": "flag", "class_name": "Nigeria Flag"},
        ]
        result = _nms_dedup_objects(objs, iou_threshold=0.45)
        labels = {r["label"] for r in result}
        assert "woman_kimono" in labels
        assert "araffe_woman_kimono" in labels
        assert "Japan Flag" not in labels
