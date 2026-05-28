"""
Build multi-view embedding text for hybrid KG similarity (semantic, visual, functional).
Used at graph generation and at runtime query encoding.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

EMBEDDING_VIEW_SEMANTIC = "semantic"
EMBEDDING_VIEW_VISUAL = "visual"
EMBEDDING_VIEW_FUNCTIONAL = "functional"


def _tokenize_label(value: str) -> str:
    return " ".join(str(value or "").lower().replace("_", " ").split())


def synthesize_embedding_views(
    label: str,
    props: Optional[Dict[str, Any]] = None,
    visual_attrs: Optional[Dict[str, str]] = None,
    profile_views: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Return semantic / visual / functional text passages for encoding.
    Explicit profile_views override synthesized content per view.
    """
    name = str(label or "").strip()
    props = props if isinstance(props, dict) else {}
    profile_views = profile_views if isinstance(profile_views, dict) else {}

    category = str(props.get("category") or "").replace("_", " ").strip()
    sub_category = str(props.get("sub_category") or "").replace("_", " ").strip()
    fmt = str(props.get("format") or "").replace("_", " ").strip()
    meal_role = str(props.get("meal_role") or "").replace("_", " ").strip()
    serving = str(props.get("serving_style") or "").replace("_", " ").strip()
    contexts = props.get("contexts") or []
    context_text = ", ".join(str(c).replace("_", " ") for c in contexts if str(c).strip())
    visual_features = props.get("visual_features") or []
    visual_feat_text = ", ".join(str(v) for v in visual_features if str(v).strip())

    semantic_parts: List[str] = [name]
    if category:
        semantic_parts.append(f"{category} item")
    if sub_category:
        semantic_parts.append(sub_category)
    if context_text:
        semantic_parts.append(f"used in {context_text}")
    semantic = profile_views.get(EMBEDDING_VIEW_SEMANTIC) or ". ".join(p for p in semantic_parts if p)

    visual_parts: List[str] = [f"visual appearance of {name}"]
    if visual_feat_text:
        visual_parts.append(f"features: {visual_feat_text}")
    if isinstance(visual_attrs, dict):
        for key in ("shape", "color", "texture", "context"):
            val = str(visual_attrs.get(key) or "").strip()
            if val:
                visual_parts.append(f"{key}: {val}")
    visual = profile_views.get(EMBEDDING_VIEW_VISUAL) or ". ".join(p for p in visual_parts if p)

    functional_parts: List[str] = [f"functional role of {name}"]
    if fmt:
        functional_parts.append(f"format {fmt}")
    if meal_role:
        functional_parts.append(f"meal role {meal_role}")
    if serving:
        functional_parts.append(f"serving {serving}")
    if context_text:
        functional_parts.append(f"context fit: {context_text}")
    functional = profile_views.get(EMBEDDING_VIEW_FUNCTIONAL) or ". ".join(p for p in functional_parts if p)

    return {
        EMBEDDING_VIEW_SEMANTIC: semantic.strip(),
        EMBEDDING_VIEW_VISUAL: visual.strip(),
        EMBEDDING_VIEW_FUNCTIONAL: functional.strip(),
    }


def combined_embedding_text(
    views: Dict[str, str],
    separator: Optional[str] = None,
) -> str:
    """Single passage for backward-compatible embedding_text field."""
    from src.reasoning.kg_settings import combined_text_separator

    sep = separator if separator is not None else combined_text_separator()
    parts = [
        views.get(EMBEDDING_VIEW_SEMANTIC, ""),
        views.get(EMBEDDING_VIEW_VISUAL, ""),
        views.get(EMBEDDING_VIEW_FUNCTIONAL, ""),
    ]
    return sep.join(p for p in parts if p)


def normalize_alias_key(label: str) -> str:
    return _tokenize_label(label)
