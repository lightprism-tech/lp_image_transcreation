"""
Compound perception labels (e.g. araffe_woman_kimono): resolve clothing vs noise tokens.

Rules and Japan->India clothing signals are loaded from the knowledge graph
(cultural_mappings.json / countries_graph.json), not from reasoning.yaml.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Dict, Optional, Set

if TYPE_CHECKING:
    from src.reasoning.knowledge_loader import KnowledgeLoader

_SCOPE_SYMBOL_TYPES = frozenset({"SYMBOL", "MYTHOLOGY", "ART"})

_DEFAULT_CLOTHING_TOKENS = {
    "kimono",
    "kimonos",
    "yukata",
    "hakama",
    "obi",
    "robe",
    "dress",
    "japanese",
    "japan",
}
_DEFAULT_PERSON_TOKENS = {
    "woman",
    "man",
    "girl",
    "boy",
    "bride",
    "groom",
    "person",
    "people",
}
_DEFAULT_NOISE_TOKENS = {"araffe", "ghost", "inflatable", "pret", "spirit"}


def _normalize_tokens(text: str) -> Set[str]:
    return {
        t
        for t in re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split()
        if len(t) > 1
    }


def _compound_config(kg_loader: Optional["KnowledgeLoader"] = None) -> Dict[str, Any]:
    if kg_loader is not None:
        return kg_loader.get_compound_label_config()
    return {}


def _cross_culture_clothing(kg_loader: Optional["KnowledgeLoader"] = None) -> Dict[str, Any]:
    if kg_loader is not None:
        return kg_loader.get_cross_culture_clothing()
    return {}


def compound_label_enabled(kg_loader: Optional["KnowledgeLoader"] = None) -> bool:
    cfg = _compound_config(kg_loader)
    if "enabled" in cfg:
        return bool(cfg.get("enabled"))
    return True


def clothing_signal_tokens(kg_loader: Optional["KnowledgeLoader"] = None) -> Set[str]:
    cfg = _compound_config(kg_loader)
    raw = cfg.get("clothing_signal_tokens")
    if isinstance(raw, list) and raw:
        return {str(t).strip().lower() for t in raw if str(t).strip()}
    cross = _cross_culture_clothing(kg_loader)
    cross_tokens = cross.get("source_tokens")
    if isinstance(cross_tokens, list) and cross_tokens:
        return {str(t).strip().lower() for t in cross_tokens if str(t).strip()}
    return set(_DEFAULT_CLOTHING_TOKENS)


def person_signal_tokens(kg_loader: Optional["KnowledgeLoader"] = None) -> Set[str]:
    cfg = _compound_config(kg_loader)
    raw = cfg.get("person_signal_tokens")
    if isinstance(raw, list) and raw:
        return {str(t).strip().lower() for t in raw if str(t).strip()}
    return set(_DEFAULT_PERSON_TOKENS)


def symbol_noise_tokens(kg_loader: Optional["KnowledgeLoader"] = None) -> Set[str]:
    cfg = _compound_config(kg_loader)
    raw = cfg.get("symbol_noise_tokens")
    if isinstance(raw, list) and raw:
        return {str(t).strip().lower() for t in raw if str(t).strip()}
    return set(_DEFAULT_NOISE_TOKENS)


def is_clothing_dominant_label(
    label_tokens: Set[str],
    *,
    is_person_region: bool = False,
    kg_loader: Optional["KnowledgeLoader"] = None,
) -> bool:
    """True when label reads as person + traditional clothing, not a symbol prop."""
    if not compound_label_enabled(kg_loader) or not label_tokens:
        return False
    clothing = clothing_signal_tokens(kg_loader)
    cfg = _compound_config(kg_loader)
    try:
        min_clothing = int(cfg.get("clothing_dominance_min_tokens", 1))
    except (TypeError, ValueError):
        min_clothing = 1
    clothing_hits = label_tokens.intersection(clothing)
    if len(clothing_hits) < min_clothing:
        return False
    if is_person_region:
        return True
    return bool(label_tokens.intersection(person_signal_tokens(kg_loader)))


def infer_obj_type_override(
    label_tokens: Set[str],
    *,
    is_person_region: bool = False,
    current_type: str = "",
    kg_loader: Optional["KnowledgeLoader"] = None,
) -> Optional[str]:
    """Force CLOTHING when compound label is apparel-dominant despite noise tokens."""
    if not is_clothing_dominant_label(
        label_tokens,
        is_person_region=is_person_region,
        kg_loader=kg_loader,
    ):
        return None
    current_upper = str(current_type or "").strip().upper()
    if current_upper in _SCOPE_SYMBOL_TYPES:
        return "CLOTHING"
    if is_person_region and current_upper in {"", "OBJECT"}:
        return "CLOTHING"
    return None


def _target_type_for_mapping(mapping: Dict[str, Any], find_node) -> str:
    target = str(mapping.get("target_element") or mapping.get("target_object") or "").strip()
    if not target:
        return ""
    node = find_node(target)
    if node is None:
        return ""
    return str(getattr(node, "type", "") or "").upper()


def approved_mapping_match_score(
    object_label: str,
    label_tokens: Set[str],
    source_element: str,
    mapping: Dict[str, Any],
    *,
    obj_type: str = "",
    is_person_region: bool = False,
    find_node=None,
    kg_loader: Optional["KnowledgeLoader"] = None,
) -> float:
    """
    Rank how well an approved mapping fits a compound perception label.
    Higher is better; 0 means no match.
    """
    source_lower = str(source_element or "").strip().lower()
    label_lower = str(object_label or "").strip().lower()
    if not source_lower or not label_lower:
        return 0.0

    try:
        conf = float(mapping.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0

    source_tokens = _normalize_tokens(source_element)
    clothing_dominant = is_clothing_dominant_label(
        label_tokens,
        is_person_region=is_person_region,
        kg_loader=kg_loader,
    )

    if source_lower == label_lower:
        return 1000.0 + conf

    if source_tokens and source_tokens.issubset(label_tokens):
        return 800.0 + conf

    if source_lower in label_tokens:
        return 700.0 + conf

    partial = any(
        token in source_lower for token in label_tokens if len(token) > 2
    )
    if not partial:
        return 0.0

    target_type = ""
    if find_node is not None:
        target_type = _target_type_for_mapping(mapping, find_node)

    if clothing_dominant:
        clothing = clothing_signal_tokens(kg_loader)
        noise = symbol_noise_tokens(kg_loader)
        source_has_clothing = bool(source_tokens.intersection(clothing))
        source_is_noise = bool(source_tokens.intersection(noise))
        target_is_symbol = target_type in _SCOPE_SYMBOL_TYPES

        if source_is_noise and not source_has_clothing and target_is_symbol:
            return 0.0

        if source_has_clothing:
            return 400.0 + conf

        if target_type == "CLOTHING" or str(mapping.get("mapping_type") or "") == "traditional_clothing_equivalent":
            return 350.0 + conf

    rule_source_type = str(mapping.get("source_type") or "").upper()
    obj_type_upper = str(obj_type or "").upper()
    if rule_source_type and obj_type_upper and rule_source_type != obj_type_upper:
        return 0.0

    return 50.0 + conf


def pick_best_approved_mapping(
    object_label: str,
    candidates: list,
    *,
    obj_type: str = "",
    is_person_region: bool = False,
    find_node=None,
    kg_loader: Optional["KnowledgeLoader"] = None,
) -> Optional[Dict[str, Any]]:
    label_tokens = _normalize_tokens(object_label)
    best: Optional[Dict[str, Any]] = None
    best_score = 0.0
    for mapping in candidates:
        if not isinstance(mapping, dict):
            continue
        source_element = str(mapping.get("source_element") or mapping.get("object_label") or "")
        score = approved_mapping_match_score(
            object_label,
            label_tokens,
            source_element,
            mapping,
            obj_type=obj_type,
            is_person_region=is_person_region,
            find_node=find_node,
            kg_loader=kg_loader,
        )
        if score > best_score:
            best_score = score
            best = mapping
    return best
