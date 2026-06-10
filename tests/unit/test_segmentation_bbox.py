"""Unit tests for Stage-1 SAM bbox sync."""

from perception.config.policy_config import sam_bbox_sync_cfg

from perception.utils.segmentation_bbox import (
    bbox_from_polygon,
    pad_bbox,
    sync_detection_bbox_from_segmentation,
    union_bbox,
)


def _policy(**overrides):
    policy = dict(sam_bbox_sync_cfg())
    policy.update(overrides)
    return policy


def test_bbox_from_polygon_axis_aligned():
    polygon = [[10.0, 20.0], [90.0, 20.0], [90.0, 70.0], [10.0, 70.0]]
    assert bbox_from_polygon(polygon, 100, 80) == [10, 20, 90, 70]


def test_union_bbox_covers_both():
    a = [0, 0, 50, 50]
    b = [40, 30, 100, 90]
    assert union_bbox(a, b) == [0, 0, 100, 90]


def test_sync_union_expands_when_sam_extends_past_detector():
    obj = {
        "id": 0,
        "bbox": [60, 40, 140, 100],
        "segmentation": {
            "enabled": True,
            "score": 0.85,
            "polygon": [[10, 10], [180, 10], [180, 110], [10, 110]],
        },
    }
    policy = _policy(coverage_mode="union", pad_ratio=0.0)
    assert sync_detection_bbox_from_segmentation(obj, 200, 120, policy) is True
    assert obj["detector_bbox"] == [60, 40, 140, 100]
    assert obj["bbox"] == [10, 10, 180, 110]


def test_sync_tight_uses_sam_only():
    obj = {
        "bbox": [0, 0, 200, 120],
        "segmentation": {
            "enabled": True,
            "score": 0.9,
            "polygon": [[50, 30], [120, 30], [120, 80], [50, 80]],
        },
    }
    policy = _policy(coverage_mode="tight", pad_ratio=0.0)
    sync_detection_bbox_from_segmentation(obj, 200, 120, policy)
    assert obj["bbox"] == [50, 30, 120, 80]


def test_pad_bbox_adds_margin():
    assert pad_bbox([10, 10, 90, 90], 0.1, 200, 200)[0] < 10
