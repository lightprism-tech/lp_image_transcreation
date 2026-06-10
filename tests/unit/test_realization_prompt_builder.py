"""Unit tests for Stage-3 inpaint prompt construction."""

from src.realization.prompt_builder import _build_bbox_instruction, build_prompt


def test_bbox_instruction_covers_edge_remnants_and_flags():
    instruction = _build_bbox_instruction(
        bbox=[100, 50, 300, 250],
        constraints={
            "polygon": [[110, 60], [290, 60], [290, 240], [110, 240]],
            "placement": "center of frame",
            "size": "medium region (~8% of image area)",
        },
        source_label="United States Flag",
        placement="center of frame",
        size_hint="medium region (~8% of image area)",
        is_flag_edit=True,
    )
    assert "bbox [100, 50, 300, 250]" in instruction
    assert "outside the bbox" in instruction.lower() or "bleed" in instruction.lower()
    assert "segmentation polygon" in instruction.lower()
    assert "stripe" in instruction.lower() or "fabric panel" in instruction.lower()


def test_build_prompt_flag_includes_edge_coverage():
    prompt, negative = build_prompt(
        original_label="United States Flag",
        new_label="India Flag",
        target_culture="India",
        constraints={
            "object_type": "FLAG",
            "detector_label": "United States Flag",
            "polygon": [[1, 2], [3, 4], [5, 6]],
        },
        bbox=[40, 30, 150, 80],
    )
    assert "India Flag" in prompt
    assert "stripe" in prompt.lower() or "fabric" in prompt.lower()
    assert "square sticker" in negative.lower() or "rectangular" in negative.lower()
