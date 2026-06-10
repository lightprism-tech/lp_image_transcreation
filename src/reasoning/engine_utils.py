"""Shared text/normalization helpers for the reasoning engine."""

from __future__ import annotations

import re
from typing import Any, List, Optional


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", normalize_text(value).lower()).strip()


def tokenize_label(value: Any) -> List[str]:
    return [t for t in normalize_key(value).split() if t]


def replace_word_in_text(text: str, original: str, target: str) -> str:
    """Replace whole-word occurrences of original with target, case-insensitive."""
    if not original or not text:
        return text
    pattern = re.compile(r"\b" + re.escape(original) + r"\b", re.IGNORECASE)
    return pattern.sub(target, text)


def coerce_positive_int(value: Any) -> Optional[int]:
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None
