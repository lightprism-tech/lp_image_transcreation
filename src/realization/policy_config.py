"""Read realization policy values from merged config (defaults.yaml is source of truth)."""

from __future__ import annotations

from typing import Any, Dict

from src.realization.config_loader import section_value


def edit_region_policy_value(config: Dict[str, Any], key: str) -> Any:
    return section_value(config, "edit_region_policy", key)


def edit_region_policy_bool(config: Dict[str, Any], key: str) -> bool:
    value = edit_region_policy_value(config, key)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def edit_region_policy_float(config: Dict[str, Any], key: str) -> float:
    return float(edit_region_policy_value(config, key))


def edit_region_policy_int(config: Dict[str, Any], key: str) -> int:
    return int(edit_region_policy_value(config, key))
