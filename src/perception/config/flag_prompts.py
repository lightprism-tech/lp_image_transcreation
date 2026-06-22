"""
Load CLIP prompts for flag detection from knowledge-base JSON or inline config.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Union

from perception.config import settings
from perception.config.policy_config import flag_detector_cfg

logger = logging.getLogger(__name__)

Cfg = Union[Mapping[str, Any], MutableMapping[str, Any]]

_DEFAULT_PROMPTS_PATH = "data/knowledge_base/flag_clip_prompts.json"

_cached_prompts: Optional["FlagClipPrompts"] = None


@dataclass(frozen=True)
class FlagClipPrompts:
    presence_prompts: List[str]
    region_presence_prompts: List[str]
    country_prompts: Dict[str, str]


def _resolve_prompts_path(cfg: Cfg) -> Path:
    raw_path = os.getenv("FLAG_DETECTOR_PROMPTS_PATH") or cfg.get("prompts_path") or _DEFAULT_PROMPTS_PATH
    path = Path(str(raw_path).strip())
    if path.is_absolute():
        return path
    return settings.BASE_DIR / path


def _parse_prompts_block(data: Mapping[str, Any]) -> FlagClipPrompts:
    presence = data.get("presence_prompts")
    region_presence = data.get("region_presence_prompts")
    country_prompts = data.get("country_prompts")

    if not isinstance(presence, list) or not presence:
        raise ValueError("flag clip prompts require a non-empty presence_prompts list")
    if not isinstance(region_presence, list) or not region_presence:
        raise ValueError("flag clip prompts require a non-empty region_presence_prompts list")
    if not isinstance(country_prompts, dict) or not country_prompts:
        raise ValueError("flag clip prompts require a non-empty country_prompts mapping")

    parsed_country: Dict[str, str] = {}
    for country, prompt in country_prompts.items():
        country_name = str(country).strip()
        prompt_text = str(prompt).strip()
        if not country_name or not prompt_text:
            continue
        parsed_country[country_name] = prompt_text

    if not parsed_country:
        raise ValueError("flag clip prompts country_prompts has no valid entries")

    return FlagClipPrompts(
        presence_prompts=[str(p).strip() for p in presence if str(p).strip()],
        region_presence_prompts=[str(p).strip() for p in region_presence if str(p).strip()],
        country_prompts=parsed_country,
    )


def load_flag_clip_prompts(cfg: Optional[Cfg] = None, *, reload: bool = False) -> FlagClipPrompts:
    """
    Load flag CLIP prompts from inline config or knowledge-base JSON.

    Inline ``flag_detector.prompts`` in settings.yaml takes precedence for tests
    and overrides. Otherwise reads ``flag_detector.prompts_path``.
    """
    global _cached_prompts

    if _cached_prompts is not None and not reload:
        return _cached_prompts

    cfg = dict(cfg or flag_detector_cfg())
    inline = cfg.get("prompts")
    if isinstance(inline, dict):
        prompts = _parse_prompts_block(inline)
        _cached_prompts = prompts
        return prompts

    path = _resolve_prompts_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"Flag detector prompts file not found: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Flag detector prompts file must be a JSON object: {path}")

    prompts = _parse_prompts_block(data)
    logger.debug(
        "Loaded flag CLIP prompts from %s (%d countries)",
        path,
        len(prompts.country_prompts),
    )
    _cached_prompts = prompts
    return prompts
