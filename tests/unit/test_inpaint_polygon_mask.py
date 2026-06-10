"""Unit tests for polygon inpaint masks."""

import numpy as np

from src.realization.inpaint import _parse_polygon_points, _polygon_to_mask_pil, _resolve_inpaint_mask_pil


def test_parse_polygon_points():
    polygon = [[1, 2], [50, 2], [50, 40], [1, 40]]
    assert _parse_polygon_points(polygon) == polygon


def test_polygon_mask_fills_shape_not_full_frame():
    polygon = [[40, 30], [150, 30], [150, 80], [40, 80]]
    mask = np.array(_polygon_to_mask_pil(polygon, 200, 120))
    assert int(mask.sum()) < 200 * 120 * 255
    assert int(mask[50, 90]) == 255
    assert int(mask[0, 0]) == 0


def test_resolve_prefers_polygon_when_enabled():
    bbox = [0, 0, 199, 119]
    polygon = [[40, 30], [150, 30], [150, 80], [40, 80]]
    mask = np.array(
        _resolve_inpaint_mask_pil(
            bbox,
            200,
            120,
            pad_pct=0.0,
            mask_polygon=polygon,
            use_polygon_mask=True,
        )
    )
    assert int(mask[50, 90]) == 255
    assert int(mask[0, 0]) == 0
