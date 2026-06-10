"""Tests for FlagDetector improvements: pre-check, dedup, cap.

Loads flag_detector.py directly to avoid heavy ML dependency chain.
"""
import importlib.util
import os
import sys
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

# Save original sys.modules state for keys we will temporarily stub
_STUBS = [
    "perception",
    "perception.config",
    "perception.config.settings",
    "perception.config.policy_config",
    "perception.config.flag_prompts",
]
_saved_modules = {k: sys.modules.get(k) for k in _STUBS}

# Ensure perception.config and settings are stubbed before loading flag_detector
_perception_pkg = ModuleType("perception")
_perception_pkg.__path__ = []
_cfg_pkg = ModuleType("perception.config")
_cfg_pkg.__path__ = []
_settings_stub = MagicMock()
_settings_stub.CLIP_MODEL_NAME = "test-clip"
_settings_stub.FLAG_DETECTOR_CONFIG = {}
_cfg_pkg.settings = _settings_stub

_policy_stub = ModuleType("perception.config.policy_config")


def _flag_cfg():
    raw = _settings_stub.FLAG_DETECTOR_CONFIG
    return dict(raw) if isinstance(raw, dict) else {}


def _cfg_bool(cfg, key):
    value = cfg[key]
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


_policy_stub.flag_detector_cfg = _flag_cfg
_policy_stub.cfg_bool = _cfg_bool
_policy_stub.cfg_float = lambda cfg, key: float(cfg[key])
_policy_stub.cfg_int = lambda cfg, key: int(cfg[key])

_prompts_stub = ModuleType("perception.config.flag_prompts")


class _TestFlagClipPrompts:
    presence_prompts = [
        "a national country flag",
        "food on a table without any flags",
    ]
    region_presence_prompts = [
        "a national flag on a pole or attached to a surface",
        "a random object that is not a flag",
    ]
    country_prompts = {
        "United States": "the flag of the United States of America with stars and stripes",
        "India": "the flag of India with saffron white green and Ashoka Chakra",
        "Japan": "the flag of Japan with a red circle on white",
        "France": "the flag of France blue white red vertical stripes",
        "Italy": "the flag of Italy green white red vertical stripes",
    }


_prompts_stub.FlagClipPrompts = _TestFlagClipPrompts
_prompts_stub.load_flag_clip_prompts = lambda cfg=None, reload=False: _TestFlagClipPrompts()

sys.modules["perception"] = _perception_pkg
sys.modules["perception.config"] = _cfg_pkg
sys.modules["perception.config.settings"] = _settings_stub
sys.modules["perception.config.policy_config"] = _policy_stub
sys.modules["perception.config.flag_prompts"] = _prompts_stub

# Load flag_detector.py bypassing __init__.py
_module_path = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "..", "src", "perception", "detectors", "flag_detector.py"
))
_spec = importlib.util.spec_from_file_location(
    "perception.detectors.flag_detector", _module_path,
    submodule_search_locations=[],
)
_flag_mod = importlib.util.module_from_spec(_spec)
try:
    _spec.loader.exec_module(_flag_mod)
finally:
    for _key, _orig in _saved_modules.items():
        if _orig is None:
            sys.modules.pop(_key, None)
        else:
            sys.modules[_key] = _orig

FlagDetector = _flag_mod.FlagDetector


@pytest.fixture
def detector():
    """Create a FlagDetector with CLIP mocked out."""
    orig_load = FlagDetector._load_clip
    FlagDetector._load_clip = lambda self: None
    _settings_stub.FLAG_DETECTOR_CONFIG = {
        "enabled": True,
        "presence_threshold": 0.72,
        "presence_relaxed_ratio": 0.85,
        "country_threshold": 0.25,
        "image_level_threshold": 0.55,
        "max_flags": 3,
        "grid_scan_enabled": True,
        "grid_tiles": 4,
        "grid_min_tile_px": 120,
        "merge_iou": 0.3,
    }
    det = FlagDetector()
    det._model = MagicMock()
    det._processor = MagicMock()
    det._device = "cpu"
    yield det
    FlagDetector._load_clip = orig_load


class TestImagePreCheck:
    def test_no_flags_skips_scan(self, detector):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        detector._clip_classify = MagicMock(return_value=[0.3, 0.7])
        result = detector.detect(img)
        assert result == []

    def test_flags_present_continues_scan(self, detector):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        call_count = [0]

        def mock_classify(crop, prompts):
            call_count[0] += 1
            if call_count[0] == 1:
                return [0.8, 0.2]
            return [0.3, 0.7]

        detector._clip_classify = mock_classify
        detector.detect(img)
        assert call_count[0] > 1


class TestMaxFlagsCap:
    def test_caps_at_max_flags(self, detector):
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        call_count = [0]

        def mock_classify(crop, prompts):
            call_count[0] += 1
            if call_count[0] == 1:
                return [0.9, 0.1]
            if len(prompts) == 2:
                return [0.85, 0.15]
            idx = call_count[0] % 5
            probs = [0.1] * len(prompts)
            probs[idx] = 0.6
            return probs

        detector._clip_classify = mock_classify
        detector._grid_enabled = False
        objects = [
            {"bbox": [0, 0, 100, 100]},
            {"bbox": [150, 0, 250, 100]},
            {"bbox": [300, 0, 400, 100]},
            {"bbox": [0, 200, 100, 300]},
            {"bbox": [150, 200, 250, 300]},
        ]
        result = detector.detect(img, objects)
        assert len(result) <= 3


class TestDeduplicateFlags:
    def test_same_country_overlapping_merged(self, detector):
        hits = [
            {"bbox": [0, 0, 100, 100], "label": "US Flag", "country": "United States",
             "confidence": 0.9, "flag_presence_score": 0.9, "country_score": 0.9, "source": "object"},
            {"bbox": [10, 10, 110, 110], "label": "US Flag", "country": "United States",
             "confidence": 0.7, "flag_presence_score": 0.7, "country_score": 0.7, "source": "grid"},
        ]
        result = detector._deduplicate_flags(hits)
        assert len(result) == 1
        assert result[0]["confidence"] == 0.9

    def test_different_countries_kept(self, detector):
        hits = [
            {"bbox": [0, 0, 100, 100], "label": "US Flag", "country": "United States",
             "confidence": 0.9, "flag_presence_score": 0.9, "country_score": 0.9, "source": "object"},
            {"bbox": [200, 200, 300, 300], "label": "Indian Flag", "country": "India",
             "confidence": 0.85, "flag_presence_score": 0.85, "country_score": 0.85, "source": "grid"},
        ]
        result = detector._deduplicate_flags(hits)
        assert len(result) == 2


class TestOverlapsAny:
    def test_no_overlap(self):
        assert FlagDetector._overlaps_any([0, 0, 50, 50], [[100, 100, 200, 200]]) is False

    def test_overlap(self):
        assert FlagDetector._overlaps_any([0, 0, 100, 100], [[10, 10, 90, 90]], 0.3) is True

    def test_empty_existing(self):
        assert FlagDetector._overlaps_any([0, 0, 100, 100], []) is False


class TestDisabled:
    def test_disabled_returns_empty(self):
        orig_load = FlagDetector._load_clip
        FlagDetector._load_clip = lambda self: None
        _settings_stub.FLAG_DETECTOR_CONFIG = {
            "enabled": False,
            "presence_threshold": 0.72,
            "presence_relaxed_ratio": 0.85,
            "country_threshold": 0.25,
            "image_level_threshold": 0.55,
            "max_flags": 3,
            "grid_scan_enabled": True,
            "grid_tiles": 4,
            "grid_min_tile_px": 120,
            "merge_iou": 0.3,
        }
        det = FlagDetector()
        result = det.detect(np.zeros((100, 100, 3), dtype=np.uint8))
        assert result == []
        FlagDetector._load_clip = orig_load
