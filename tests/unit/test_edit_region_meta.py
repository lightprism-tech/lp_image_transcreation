"""Unit tests for edit region placement and size metadata."""

from src.reasoning.edit_region_meta import (
    build_transformation_region_meta,
    describe_bbox_placement,
    describe_bbox_size,
    resolve_effective_polygon,
    resolve_edit_region_constraints,
)


def test_describe_bbox_placement_upper_right():
    placement = describe_bbox_placement([700, 50, 950, 250], 1000, 800)
    assert "upper" in placement
    assert "right" in placement


def test_describe_bbox_size_medium():
    size = describe_bbox_size([100, 100, 400, 400], 1000, 1000)
    assert "medium" in size or "large" in size
    assert "%" in size


def test_build_transformation_region_meta_uses_edit_region_bbox():
    obj = {
        "id": 1,
        "bbox": [0, 0, 10, 10],
        "edit_region": {"bbox": [513, 104, 722, 299]},
    }
    scene_graph = {
        "layout": {"image_shape": [989, 651, 3]},
        "objects": [obj],
    }
    meta = build_transformation_region_meta(obj, scene_graph)
    assert meta["object_id"] == 1
    assert meta["bbox"] == [513, 104, 722, 299]
    assert meta.get("placement")
    assert meta.get("size")


def test_resolve_effective_polygon_from_segmentation():
    obj = {
        "segmentation": {
            "enabled": True,
            "polygon": [[10, 20], [90, 20], [90, 70], [10, 70]],
        }
    }
    assert resolve_effective_polygon(obj) == [[10, 20], [90, 20], [90, 70], [10, 70]]


def test_build_transformation_region_meta_includes_polygon():
    polygon = [[40, 30], [150, 30], [150, 80], [40, 80]]
    obj = {
        "id": 2,
        "bbox": [40, 30, 150, 80],
        "segmentation": {"enabled": True, "polygon": polygon},
    }
    meta = build_transformation_region_meta(obj, {"layout": {"image_shape": [200, 120, 3]}})
    assert meta["polygon"] == polygon


def test_resolve_edit_region_constraints_for_stage3():
    obj = {
        "edit_region": {"bbox": [1, 2, 3, 4]},
        "detector_bbox": [0, 0, 10, 10],
        "segmentation": {"enabled": True, "polygon": [[1, 1], [5, 1], [5, 5]]},
    }
    constraints = resolve_edit_region_constraints(obj)
    assert constraints["polygon"] == [[1, 1], [5, 1], [5, 5]]
    assert constraints["edit_region"]["bbox"] == [1, 2, 3, 4]
