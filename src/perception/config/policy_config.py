"""
Read Stage-1 policy values from loaded settings (YAML is the single source of defaults).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, MutableMapping, Union

from perception.config import settings

Cfg = Union[Mapping[str, Any], MutableMapping[str, Any]]


def pipeline_cfg() -> Dict[str, Any]:
    raw = getattr(settings, "PIPELINE_CONFIG", None)
    return dict(raw) if isinstance(raw, dict) else {}


def sam_bbox_sync_cfg() -> Dict[str, Any]:
    raw = getattr(settings, "SAM_BBOX_SYNC_CONFIG", None)
    return dict(raw) if isinstance(raw, dict) else {}


def sam_segmentation_cfg() -> Dict[str, Any]:
    raw = getattr(settings, "SAM_SEGMENTATION_CONFIG", None)
    return dict(raw) if isinstance(raw, dict) else {}


def output_cfg() -> Dict[str, Any]:
    raw = getattr(settings, "OUTPUT_CONFIG", None)
    return dict(raw) if isinstance(raw, dict) else {}


def flag_detector_cfg() -> Dict[str, Any]:
    raw = getattr(settings, "FLAG_DETECTOR_CONFIG", None)
    return dict(raw) if isinstance(raw, dict) else {}


def semantic_region_cfg() -> Dict[str, Any]:
    raw = getattr(settings, "SEMANTIC_REGION_CONFIG", None)
    return dict(raw) if isinstance(raw, dict) else {}


def cfg_value(cfg: Cfg, key: str) -> Any:
    if key not in cfg:
        raise KeyError(f"Missing perception config key: {key}")
    return cfg[key]


def cfg_float(cfg: Cfg, key: str) -> float:
    return float(cfg_value(cfg, key))


def cfg_int(cfg: Cfg, key: str) -> int:
    return int(cfg_value(cfg, key))


def cfg_bool(cfg: Cfg, key: str) -> bool:
    value = cfg_value(cfg, key)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def cfg_str(cfg: Cfg, key: str) -> str:
    return str(cfg_value(cfg, key)).strip()


def cfg_list(cfg: Cfg, key: str) -> List[Any]:
    value = cfg_value(cfg, key)
    if not isinstance(value, list):
        raise TypeError(f"Config key {key} must be a list")
    return value


def nested_cfg(cfg: Cfg, *keys: str) -> Dict[str, Any]:
    current: Any = cfg
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing nested perception config: {'.'.join(keys)}")
        current = current[key]
    if not isinstance(current, dict):
        raise TypeError(f"Nested config {'.'.join(keys)} must be a mapping")
    return dict(current)
