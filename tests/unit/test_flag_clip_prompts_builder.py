"""Tests for KB-driven flag CLIP prompt generation."""
from pathlib import Path

from scripts.knowledge_graph.flag_clip_prompts_builder import build_flag_clip_prompts


def test_build_flag_clip_prompts_includes_countries_and_overrides():
    root = Path(__file__).resolve().parents[2]
    payload = build_flag_clip_prompts(
        countries_path=str(root / "scripts" / "knowledge_graph" / "countries.json"),
        profiles_path=str(root / "scripts" / "knowledge_graph" / "embedding_profiles.json"),
        config_path=str(root / "scripts" / "knowledge_graph" / "flag_clip_prompts_config.json"),
    )
    country_prompts = payload.get("country_prompts") or {}
    assert len(country_prompts) >= 20
    assert "United States" in country_prompts
    assert "stars and stripes" in country_prompts["United States"]
    assert "United Kingdom" in country_prompts
    assert payload.get("presence_prompts")
