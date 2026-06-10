"""Load dotted-path prompts from a YAML file with a top-level ``prompts`` section."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml


def load_prompts_from_yaml(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    prompts = data.get("prompts", {})
    return prompts if isinstance(prompts, dict) else {}


def get_prompt(prompts: Dict[str, Any], path: str, default: str = "") -> str:
    node: Any = prompts
    for key in (path or "").split("."):
        if not isinstance(node, dict):
            return default
        node = node.get(key)
    return str(node) if isinstance(node, str) else default


def get_prompt_dict(prompts: Dict[str, Any], path: str, default: Dict[str, Any] | None = None) -> Dict[str, Any]:
    default = default or {}
    node: Any = prompts
    for key in (path or "").split("."):
        if not isinstance(node, dict):
            return dict(default)
        node = node.get(key)
    return dict(node) if isinstance(node, dict) else dict(default)


def get_prompt_list(prompts: Dict[str, Any], path: str, default: List[Any] | None = None) -> list:
    default = default or []
    node: Any = prompts
    for key in (path or "").split("."):
        if not isinstance(node, dict):
            return list(default)
        node = node.get(key)
    return list(node) if isinstance(node, list) else list(default)
