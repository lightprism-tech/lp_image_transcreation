"""Unit tests for pre-inpaint bbox validation."""

from src.realization.config_loader import load_realization_config
from src.realization.edit_bbox_validation import assess_inpaint_bbox


def _policy():
    return load_realization_config()["edit_region_policy"]


def test_rejects_bbox_that_is_too_large():
    bbox = [0, 0, 900, 900]
    ok, reason = assess_inpaint_bbox(bbox, 1000, 1000, policy=_policy())
    assert not ok
    assert reason == "bbox_area_too_large"


def test_accepts_reasonable_flag_bbox():
    bbox = [500, 100, 700, 280]
    ok, reason = assess_inpaint_bbox(
        bbox,
        1000,
        800,
        policy=_policy(),
        constraints={"detector_backend": "clip_flag_detector"},
    )
    assert ok
    assert reason == ""
