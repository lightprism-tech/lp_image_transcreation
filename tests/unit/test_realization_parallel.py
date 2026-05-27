"""Tests for Stage 3 parallel inpainting batching."""
import os
import tempfile

import numpy as np
import pytest
from PIL import Image
from unittest.mock import MagicMock, patch

from src.realization.engine import RealizationEngine
from src.realization.models import EditPlan, ReplaceAction


@pytest.fixture(autouse=True)
def _mock_inpainter():
    with patch("src.realization.engine.get_inpainter", return_value=MagicMock()):
        yield


@pytest.fixture
def engine():
    return RealizationEngine()


def _action(object_id, bbox, original="obj", new="new_obj"):
    return ReplaceAction(
        object_id=object_id,
        original=original,
        new=new,
        bbox=bbox,
        constraints={},
    )


class TestBboxesOverlap:
    def test_no_overlap(self, engine):
        a = _action(0, [0, 0, 50, 50])
        b = _action(1, [200, 200, 300, 300])
        assert engine._bboxes_overlap(a, b) is False

    def test_overlap(self, engine):
        a = _action(0, [0, 0, 100, 100])
        b = _action(1, [50, 50, 150, 150])
        assert engine._bboxes_overlap(a, b) is True

    def test_contained(self, engine):
        a = _action(0, [0, 0, 200, 200])
        b = _action(1, [50, 50, 150, 150])
        assert engine._bboxes_overlap(a, b) is True

    def test_missing_bbox(self, engine):
        a = _action(0, [0, 0, 100, 100])
        b = ReplaceAction(object_id=1, original="x", new="y", bbox=[], constraints={})
        assert engine._bboxes_overlap(a, b) is False


class TestBuildParallelBatches:
    def test_empty_replacements(self, engine):
        assert engine._build_parallel_batches("img.png", []) == []

    def test_single_replacement(self, engine):
        actions = [_action(0, [0, 0, 100, 100])]
        batches = engine._build_parallel_batches("img.png", actions)
        assert len(batches) == 1
        assert len(batches[0]) == 1

    def test_non_overlapping_same_batch(self, engine):
        actions = [
            _action(0, [0, 0, 50, 50]),
            _action(1, [200, 200, 300, 300]),
            _action(2, [400, 400, 500, 500]),
        ]
        batches = engine._build_parallel_batches("img.png", actions)
        assert len(batches) == 1
        assert len(batches[0]) == 3

    def test_overlapping_separate_batches(self, engine):
        actions = [
            _action(0, [0, 0, 100, 100]),
            _action(1, [50, 50, 150, 150]),
        ]
        batches = engine._build_parallel_batches("img.png", actions)
        assert len(batches) == 2
        assert len(batches[0]) == 1
        assert len(batches[1]) == 1

    def test_mixed_overlap(self, engine):
        actions = [
            _action(0, [0, 0, 100, 100]),
            _action(1, [500, 500, 600, 600]),
            _action(2, [50, 50, 150, 150]),
        ]
        batches = engine._build_parallel_batches("img.png", actions)
        assert len(batches) == 2
        batch0_ids = {a.object_id for a in batches[0]}
        assert 0 in batch0_ids
        assert 1 in batch0_ids
        batch1_ids = {a.object_id for a in batches[1]}
        assert 2 in batch1_ids


class TestCompositeBatchResults:
    def test_composite_applies_bbox_region(self, engine, tmp_path):
        base_arr = np.zeros((100, 200, 3), dtype=np.uint8)
        base_path = str(tmp_path / "base.png")
        Image.fromarray(base_arr).save(base_path)

        edited_arr = np.full((100, 200, 3), 255, dtype=np.uint8)
        edited_path = str(tmp_path / "edited.png")
        Image.fromarray(edited_arr).save(edited_path)

        results = [
            {
                "idx": 0,
                "action": _action(0, [10, 10, 50, 50]),
                "status": "succeeded",
                "path": edited_path,
            }
        ]
        out_path = engine._composite_batch_results(base_path, results)
        assert out_path is not None
        assert os.path.exists(out_path)
        out_arr = np.array(Image.open(out_path).convert("RGB"))
        assert out_arr[20, 20, 0] == 255
        assert out_arr[0, 0, 0] == 0
        os.remove(out_path)

    def test_composite_no_succeeded(self, engine, tmp_path):
        base_path = str(tmp_path / "base.png")
        Image.fromarray(np.zeros((50, 50, 3), dtype=np.uint8)).save(base_path)
        results = [{"idx": 0, "action": _action(0, [0, 0, 10, 10]), "status": "failed", "path": None}]
        out = engine._composite_batch_results(base_path, results)
        assert out is None


class TestGenerateWithParallelBatches:
    def test_generate_no_replacements(self, engine):
        plan = EditPlan(preserve=[], replace=[], edit_text=[])
        result = engine.generate(plan, "input.jpg")
        assert result == ""

    def test_generate_stats_tracked(self, engine, tmp_path):
        img_path = str(tmp_path / "src.png")
        Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(img_path)
        plan = EditPlan(
            preserve=[],
            replace=[_action(0, [0, 0, 10, 10], "hamburger", "Vada Pav")],
            edit_text=[],
        )
        engine._replace_object = MagicMock(return_value=None)
        engine.generate(plan, img_path)
        metrics = engine.get_run_metrics()
        assert metrics["replace_actions_planned"] == 1
