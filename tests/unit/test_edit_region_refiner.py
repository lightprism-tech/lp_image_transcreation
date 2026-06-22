"""Unit tests for visual edit-region refinement."""

import cv2
import numpy as np
import pytest

from src.reasoning.edit_region_refiner import (
    _bbox_from_polygon,
    _trim_text_bbox_visual,
    refine_scene_graph_edit_regions,
)


@pytest.fixture
def white_image_with_black_box(tmp_path):
    image = np.full((120, 200, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 30), (150, 80), (0, 0, 0), thickness=-1)
    path = tmp_path / "box.png"
    cv2.imwrite(str(path), image)
    return str(path), image


def test_bbox_from_polygon_clips_to_frame():
    polygon = [[10.0, 20.0], [90.0, 20.0], [90.0, 70.0], [10.0, 70.0]]
    bbox = _bbox_from_polygon(polygon, width=100, height=80)
    assert bbox == [10, 20, 90, 70]


def test_trim_text_bbox_visual_tightens_ocr_padding(white_image_with_black_box):
    _, image = white_image_with_black_box
    loose = [20, 10, 180, 100]
    trimmed = _trim_text_bbox_visual(image, loose)
    assert trimmed is not None
    assert trimmed[0] >= 35
    assert trimmed[2] <= 155
    assert trimmed[1] >= 25
    assert trimmed[3] <= 85


def test_refine_scene_graph_uses_sam_polygon_over_detector(white_image_with_black_box):
    image_path, _ = white_image_with_black_box
    scene_graph = {
        "metadata": {"image_path": image_path},
        "objects": [
            {
                "id": 0,
                "class_name": "food",
                "bbox": [0, 0, 199, 119],
                "segmentation": {
                    "enabled": True,
                    "score": 0.9,
                    "polygon": [[40, 30], [150, 30], [150, 80], [40, 80]],
                },
            }
        ],
        "visual_regions": [{"id": 0, "bbox": [0, 0, 199, 119]}],
        "text": {"extracted": [], "regions": []},
    }
    summary = refine_scene_graph_edit_regions(scene_graph, image_path=image_path)
    assert summary["objects_refined"] == 1
    refined = scene_graph["objects"][0]["bbox"]
    assert refined != [0, 0, 199, 119]
    assert refined[0] >= 35
    assert scene_graph["objects"][0]["edit_region"]["refinement_source"] == "sam_polygon"
    assert scene_graph["visual_regions"][0]["bbox"] == refined


def test_refine_text_region_prefers_visual_trim(white_image_with_black_box):
    image_path, _ = white_image_with_black_box
    scene_graph = {
        "metadata": {"image_path": image_path},
        "objects": [],
        "text": {
            "extracted": [
                {
                    "text": "Hello",
                    "bbox": [10, 5, 190, 110],
                }
            ],
            "regions": [],
        },
    }
    summary = refine_scene_graph_edit_regions(scene_graph, image_path=image_path)
    assert summary["text_regions_refined"] == 1
    item = scene_graph["text"]["extracted"][0]
    assert item["edit_region"]["refinement_source"] == "visual_ink_trim"
    assert item["bbox"][0] > 10
