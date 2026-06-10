"""
Build data/knowledge_base/flag_clip_prompts.json from countries.json,
embedding_profiles.json, and flag_clip_prompts_config.json.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))


def _normalize_key(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _profile_for_flag_label(
    flag_label: str,
    profiles: Dict[str, Any],
    aliases: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    profile_map = profiles.get("profiles")
    if not isinstance(profile_map, dict):
        return None

    candidates = {_normalize_key(flag_label)}
    candidates.add(_normalize_key(flag_label.replace(" Flag", "")))
    for alias, profile_key in (aliases or {}).items():
        if _normalize_key(alias) in candidates:
            profile = profile_map.get(profile_key)
            if isinstance(profile, dict):
                return profile
    for profile_key, profile in profile_map.items():
        if not isinstance(profile, dict):
            continue
        if "flag" not in profile_key:
            continue
        semantic = _normalize_key(str(profile.get("semantic") or ""))
        if any(token in semantic for token in candidates):
            return profile
    return None


def _prompt_from_profile(country_label: str, profile: Dict[str, Any]) -> str:
    clip_prompt = str(profile.get("clip_prompt") or "").strip()
    if clip_prompt:
        return clip_prompt
    visual = str(profile.get("visual") or "").strip()
    semantic = str(profile.get("semantic") or "").strip()
    if visual:
        return f"the flag of {country_label} with {visual}"
    if semantic:
        return f"the flag of {country_label}, {semantic}"
    return ""


def build_flag_clip_prompts(
    *,
    countries_path: Optional[str] = None,
    profiles_path: Optional[str] = None,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    countries_path = countries_path or os.path.join(_SCRIPT_DIR, "countries.json")
    profiles_path = profiles_path or os.path.join(_SCRIPT_DIR, "embedding_profiles.json")
    config_path = config_path or os.path.join(_SCRIPT_DIR, "flag_clip_prompts_config.json")

    config = _load_json(config_path)
    countries_data = _load_json(countries_path)
    profiles_data = _load_json(profiles_path)

    presence_prompts = list(config.get("presence_prompts") or [])
    region_presence_prompts = list(config.get("region_presence_prompts") or [])
    template = str(config.get("country_prompt_template") or "the flag of {country_label} national flag {flag_label}")
    overrides = dict(config.get("country_prompt_overrides") or {})

    country_prompts: Dict[str, str] = dict(overrides)
    aliases = profiles_data.get("aliases") if isinstance(profiles_data.get("aliases"), dict) else {}
    profiles = profiles_data.get("profiles") if isinstance(profiles_data.get("profiles"), dict) else {}

    countries = countries_data
    if isinstance(countries_data, dict):
        countries = countries_data.get("countries")
    if isinstance(countries, list):
        for entry in countries:
            if not isinstance(entry, dict):
                continue
            country_label = str(entry.get("label") or "").strip()
            if not country_label or country_label in country_prompts:
                continue
            attributes = entry.get("attributes")
            if not isinstance(attributes, dict):
                continue
            flag_labels = attributes.get("flag")
            if not isinstance(flag_labels, list) or not flag_labels:
                continue
            flag_label = str(flag_labels[0] or "").strip()
            if not flag_label:
                continue
            profile = _profile_for_flag_label(flag_label, profiles_data, aliases)
            prompt = _prompt_from_profile(country_label, profile) if profile else ""
            if not prompt:
                prompt = template.format(country_label=country_label, flag_label=flag_label)
            country_prompts[country_label] = prompt

    return {
        "description": "CLIP zero-shot prompts for Stage-1 flag detection. Generated from countries.json and embedding_profiles.json.",
        "presence_prompts": presence_prompts,
        "region_presence_prompts": region_presence_prompts,
        "country_prompts": dict(sorted(country_prompts.items())),
    }


def write_flag_clip_prompts(
    output_path: Optional[str] = None,
    **build_kwargs: Any,
) -> str:
    output_path = output_path or os.path.join(
        _PROJECT_ROOT,
        "data",
        "knowledge_base",
        "flag_clip_prompts.json",
    )
    payload = build_flag_clip_prompts(**build_kwargs)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    logger.info(
        "Wrote flag CLIP prompts (%d countries) to %s",
        len(payload.get("country_prompts") or {}),
        output_path,
    )
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    write_flag_clip_prompts()
