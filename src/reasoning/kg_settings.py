"""
KG and embedding settings from graph artifacts, embedding_profiles.json, or kg_config.yaml.

Runtime ranking weights and thresholds are loaded from reasoning.yaml via policy_config;
this module supplies graph/embedding layout and build-time defaults.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

_KG_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def _kg_config_paths() -> List[Path]:
    repo_root = Path(__file__).resolve().parents[2]
    return [
        repo_root / "scripts" / "knowledge_graph" / "kg_config.yaml",
        Path("/app/scripts/knowledge_graph/kg_config.yaml"),
    ]


def load_kg_config_file() -> Dict[str, Any]:
    global _KG_CONFIG_CACHE
    if _KG_CONFIG_CACHE is not None:
        return _KG_CONFIG_CACHE
    for path in _kg_config_paths():
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    _KG_CONFIG_CACHE = yaml.safe_load(handle) or {}
                    return _KG_CONFIG_CACHE
            except (OSError, yaml.YAMLError) as exc:
                logger.warning("Could not load kg_config from %s: %s", path, exc)
    _KG_CONFIG_CACHE = {}
    return _KG_CONFIG_CACHE


def kg_section(name: str, graph_knowledge: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if graph_knowledge and isinstance(graph_knowledge.get(name), dict):
        return dict(graph_knowledge[name])
    file_cfg = load_kg_config_file()
    block = file_cfg.get(name) or {}
    return dict(block) if isinstance(block, dict) else {}


def _normalize_view_weights(raw: Dict[str, Any]) -> Dict[str, float]:
    parsed: Dict[str, float] = {}
    for key, value in raw.items():
        key_text = str(key or "").strip().lower()
        if not key_text:
            continue
        try:
            parsed[key_text] = float(value)
        except (TypeError, ValueError):
            continue
    total = sum(parsed.values())
    if total <= 0:
        return parsed
    return {k: v / total for k, v in parsed.items()}


def embedding_view_names(
    graph_embeddings: Optional[Dict[str, Any]] = None,
    profiles_data: Optional[Dict[str, Any]] = None,
) -> List[str]:
    if isinstance(graph_embeddings, dict):
        views = graph_embeddings.get("views")
        if isinstance(views, list) and views:
            return [str(v).strip() for v in views if str(v).strip()]
    if isinstance(profiles_data, dict):
        cfg = profiles_data.get("config") or {}
        if isinstance(cfg, dict):
            views = cfg.get("view_names")
            if isinstance(views, list) and views:
                return [str(v).strip() for v in views if str(v).strip()]
    emb = kg_section("embeddings")
    views = emb.get("views")
    if isinstance(views, list) and views:
        return [str(v).strip() for v in views if str(v).strip()]
    return []


def embedding_view_weights(
    graph_embeddings: Optional[Dict[str, Any]] = None,
    profiles_data: Optional[Dict[str, Any]] = None,
    graph_knowledge: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    try:
        from src.reasoning.policy_config import get_policy_float_dict

        configured = get_policy_float_dict("hybrid_candidate_ranking.embedding_view_weights")
        if configured:
            return _normalize_view_weights(configured)
    except (KeyError, TypeError):
        pass

    if isinstance(graph_embeddings, dict):
        weights = graph_embeddings.get("view_weights")
        if isinstance(weights, dict) and weights:
            return _normalize_view_weights(weights)

    if isinstance(profiles_data, dict):
        cfg = profiles_data.get("config") or {}
        if isinstance(cfg, dict):
            weights = cfg.get("view_weights")
            if isinstance(weights, dict) and weights:
                return _normalize_view_weights(weights)

    emb = kg_section("embeddings", graph_knowledge=graph_knowledge)
    weights = emb.get("view_weights")
    if isinstance(weights, dict) and weights:
        return _normalize_view_weights(weights)
    return {}


def default_embedding_model(
    graph_embeddings: Optional[Dict[str, Any]] = None,
    graph_knowledge: Optional[Dict[str, Any]] = None,
) -> str:
    if isinstance(graph_embeddings, dict):
        model = str(graph_embeddings.get("model") or "").strip()
        if model:
            return model
    emb = kg_section("embeddings", graph_knowledge=graph_knowledge)
    return str(emb.get("model") or "").strip()


def property_scoring_defaults(graph_knowledge: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    try:
        from src.reasoning.policy_config import get_policy_float_dict

        configured = get_policy_float_dict("hybrid_candidate_ranking.property_scoring")
        if configured:
            return configured
    except (KeyError, TypeError):
        pass
    raw = kg_section("property_scoring", graph_knowledge=graph_knowledge)
    return {
        str(k): float(v)
        for k, v in raw.items()
        if str(k).strip()
    }


def meal_role_filter_config(graph_knowledge: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    try:
        from src.reasoning.policy_config import get_policy

        configured = get_policy("hybrid_candidate_ranking.meal_role_filter")
        if isinstance(configured, dict):
            return configured
    except (KeyError, TypeError):
        pass
    return kg_section("meal_role_filter", graph_knowledge=graph_knowledge)


def build_graph_knowledge_block(kg_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Snapshot written into countries_graph.json for reproducible runtime defaults."""
    cfg = kg_config if kg_config is not None else load_kg_config_file()
    knowledge = dict(cfg.get("knowledge") or {})
    knowledge["property_scoring"] = dict(cfg.get("property_scoring") or {})
    knowledge["meal_role_filter"] = dict(cfg.get("meal_role_filter") or {})
    embeddings = dict(cfg.get("embeddings") or {})
    knowledge["embedding_model"] = embeddings.get("model")
    knowledge["embedding_view_weights"] = dict(embeddings.get("view_weights") or {})
    knowledge["embedding_views"] = list(embeddings.get("views") or [])
    knowledge["hybrid_ranking_weights"] = dict(cfg.get("hybrid_ranking_weights") or {})
    return knowledge


def combined_text_separator(
    profiles_data: Optional[Dict[str, Any]] = None,
    graph_knowledge: Optional[Dict[str, Any]] = None,
) -> str:
    if isinstance(profiles_data, dict):
        cfg = profiles_data.get("config") or {}
        if isinstance(cfg, dict):
            sep = str(cfg.get("combined_text_separator") or "").strip()
            if sep:
                return sep
    emb = kg_section("embeddings", graph_knowledge=graph_knowledge)
    return str(emb.get("combined_text_separator") or " | ").strip() or " | "
