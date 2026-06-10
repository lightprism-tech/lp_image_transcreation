"""Tests for KB-driven flag CLIP prompt loading."""
import json
from pathlib import Path

import pytest

from perception.config.flag_prompts import FlagClipPrompts, load_flag_clip_prompts


@pytest.fixture
def prompts_file(tmp_path: Path) -> Path:
    data = {
        "presence_prompts": ["a national country flag", "no flag here"],
        "region_presence_prompts": ["flag on pole", "not a flag"],
        "country_prompts": {
            "United States": "us flag prompt",
            "India": "india flag prompt",
        },
    }
    path = tmp_path / "flag_clip_prompts.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_from_knowledge_base_file():
    prompts = load_flag_clip_prompts(reload=True)
    assert isinstance(prompts, FlagClipPrompts)
    assert len(prompts.presence_prompts) >= 2
    assert "United States" in prompts.country_prompts
    assert "Japan" in prompts.country_prompts


def test_load_from_custom_path(prompts_file: Path):
    prompts = load_flag_clip_prompts(
        {"prompts_path": str(prompts_file)},
        reload=True,
    )
    assert prompts.country_prompts["India"] == "india flag prompt"


def test_inline_prompts_override_file(prompts_file: Path):
    prompts = load_flag_clip_prompts(
        {
            "prompts_path": str(prompts_file),
            "prompts": {
                "presence_prompts": ["flag present"],
                "region_presence_prompts": ["flag region"],
                "country_prompts": {"France": "french flag"},
            },
        },
        reload=True,
    )
    assert prompts.presence_prompts == ["flag present"]
    assert prompts.country_prompts == {"France": "french flag"}


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_flag_clip_prompts(
            {"prompts_path": str(tmp_path / "missing.json")},
            reload=True,
        )
