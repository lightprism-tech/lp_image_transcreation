"""OCR text-region rewrite planning for document-style images."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Set

from src.reasoning.engine_utils import normalize_key
from src.reasoning.kg_reasoning_support import collect_heuristic_tokens
from src.reasoning.llm_client import LLMClient
from src.reasoning.policy_config import (
    get_policy,
    get_policy_bool,
    get_policy_float,
    get_policy_int,
)
from src.reasoning.prompt_config import get_prompt_list, require_prompt

logger = logging.getLogger(__name__)


def placeholder_text_tokens(kg_loader=None) -> Set[str]:
    if kg_loader is not None:
        return collect_heuristic_tokens(kg_loader, "placeholder_text")
    return {
        str(t).strip().lower()
        for t in get_prompt_list("tokens.placeholder_text", [])
        if str(t).strip()
    }


def build_text_edits_for_document(
    scene_graph: Dict[str, Any], target_culture: str, llm_client: Optional[LLMClient] = None
) -> List[Dict[str, Any]]:
    """
    Build simple text-region transcreation edits for document/infographic style images.
    """
    text = scene_graph.get("text") or {}
    extracted = text.get("extracted") or []
    if not isinstance(extracted, list):
        return []

    edits: List[Dict[str, Any]] = []
    rewrite_cache: Dict[str, str] = {}
    max_edits = get_policy_int("text_edits.max_per_image")
    scene_context = ((scene_graph.get("scene") or {}).get("description") or "").strip()
    full_text = (text.get("full_text") or "").strip()
    for item in extracted:
        if not isinstance(item, dict):
            continue
        original = item.get("text")
        bbox = item.get("bbox")
        if not isinstance(original, str) or not original.strip():
            continue
        original_clean = original.strip()
        if len(original_clean) <= get_policy_int("text_edits.min_ocr_length"):
            continue
        if not re.search(r"[A-Za-z0-9]", original_clean):
            continue
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue
        culture_title = rewrite_culture_title_text(original_clean, target_culture, scene_context)
        if culture_title:
            translated = culture_title
            rewrite_cache[normalize_key(original_clean)] = translated
        elif is_placeholder_text_dynamic(original_clean, llm_client=llm_client):
            logger.info("Skipping placeholder OCR text rewrite: '%s'", original_clean[:80])
            continue
        else:
            cache_key = normalize_key(original_clean)
            translated = rewrite_cache.get(cache_key)
            if translated is None:
                translated = rewrite_text_for_region(
                    original=original_clean,
                    target_culture=target_culture,
                    image_type=((scene_graph.get("image_type") or {}).get("type") or ""),
                    scene_context=scene_context,
                    full_text=full_text,
                    bbox=bbox,
                    style=item.get("style") if isinstance(item.get("style"), dict) else None,
                    llm_client=llm_client,
                )
                rewrite_cache[cache_key] = translated

        if translated != original:
            logger.info(
                "Text rewrite planned: '%s' -> '%s' (bbox=%s)",
                original[:80],
                translated[:80],
                bbox[:4],
            )
            edits.append(
                {
                    "bbox": [int(round(float(x))) for x in bbox[:4]],
                    "original": original,
                    "translated": translated,
                    "style": item.get("style") if isinstance(item.get("style"), dict) else None,
                }
            )
        if len(edits) >= max_edits:
            break
    return edits


def rewrite_text_for_region(
    original: str,
    target_culture: str,
    image_type: str,
    scene_context: str,
    full_text: str,
    bbox: Optional[List[int]] = None,
    style: Optional[Dict[str, Any]] = None,
    llm_client: Optional[LLMClient] = None,
) -> str:
    original_clean = (original or "").strip()
    if not original_clean:
        return original
    if is_placeholder_text_dynamic(original_clean, llm_client=llm_client):
        return original_clean
    if llm_client is None:
        global_token = str(get_policy("text_edits.global_rewrite_token"))
        rewrite_template = str(get_policy("text_edits.global_rewrite_template"))
        candidate = re.sub(
            rf"\b{re.escape(global_token)}\b",
            rewrite_template.format(target_culture=target_culture),
            original_clean,
            flags=re.IGNORECASE,
        )
        return validate_rewrite_constraints(original_clean, candidate, bbox=bbox, style=style)
    try:
        max_chars = estimate_max_chars_for_region(original_clean, bbox=bbox, style=style)
        template = require_prompt("rewrite_text_region.template")
        prompt = template.format(
            target_culture=target_culture,
            image_type=image_type,
            scene_context=scene_context,
            neighbor_text=full_text[: get_policy_int("text_edits.neighbor_context_max_chars")],
            original_text=original_clean,
            max_chars=max_chars,
        )
        result = llm_client.generate_reasoning(prompt)
        candidates = result.get("candidates")
        if isinstance(candidates, list):
            best = pick_best_rewrite_candidate(original_clean, candidates, bbox=bbox, style=style)
            if best:
                return best
        rewritten = result.get("rewritten_text")
        if isinstance(rewritten, str) and rewritten.strip():
            return validate_rewrite_constraints(original_clean, rewritten.strip(), bbox=bbox, style=style)
    except Exception:
        pass
    return original_clean


def estimate_max_chars_for_region(
    original: str, bbox: Optional[List[int]], style: Optional[Dict[str, Any]]
) -> int:
    sizing = get_policy("text_rewrite_sizing")
    if not isinstance(sizing, dict):
        sizing = {}
    default_font = float(sizing.get("default_font_size", 14))
    if not bbox or len(bbox) < 4:
        return max(
            int(sizing.get("fallback_min_chars", 12)),
            int(len(original) * float(sizing.get("fallback_len_multiplier", 1.3))),
        )
    width = max(1.0, float(max(bbox[0], bbox[2]) - min(bbox[0], bbox[2])))
    height = max(1.0, float(max(bbox[1], bbox[3]) - min(bbox[1], bbox[3])))
    font_size = float((style or {}).get("font_size", default_font))
    avg_char_w = max(
        float(sizing.get("min_char_width", 5.0)),
        font_size * float(sizing.get("char_width_font_ratio", 0.55)),
    )
    max_chars_per_line = int(width / avg_char_w)
    max_lines = max(1, int(height / (font_size * float(sizing.get("line_height_font_ratio", 1.35)))))
    max_chars = max_chars_per_line * max_lines
    return max(
        int(sizing.get("min_max_chars", 8)),
        min(int(sizing.get("max_max_chars", 200)), max_chars),
    )


def is_placeholder_text(text: str) -> bool:
    compact = re.sub(r"[^A-Za-z0-9]+", "", text or "")
    min_compact = get_policy_int("text_edits.placeholder_min_compact_len")
    if compact and len(set(compact.lower())) == 1 and len(compact) >= min_compact:
        return True
    words = re.findall(r"[A-Za-z]+", (text or "").lower())
    if not words:
        return False
    placeholder_hits = sum(1 for word in words if word in placeholder_text_tokens())
    return placeholder_hits >= get_policy_int("text_edits.placeholder_min_hits")


def is_placeholder_text_dynamic(text: str, llm_client: Optional[LLMClient] = None) -> bool:
    """Heuristic placeholder detection with optional LLM fallback."""
    if is_placeholder_text(text):
        return True
    if (not get_policy_bool("enable_llm_placeholder_classifier")) or llm_client is None:
        return False
    cleaned = (text or "").strip()
    if len(cleaned) < get_policy_int("text_edits.placeholder_classifier_min_len"):
        return False
    words = re.findall(r"[A-Za-z]+", cleaned.lower())
    if not words:
        return False
    unique_ratio = float(len(set(words))) / float(len(words))
    likely_ambiguous = (
        len(words) >= get_policy_int("text_edits.placeholder_ambiguous_min_words")
        and unique_ratio <= get_policy_float("text_edits.placeholder_ambiguous_unique_ratio")
    ) or (
        len(words) >= get_policy_int("text_edits.placeholder_ambiguous_long_min_words")
        and unique_ratio <= get_policy_float("text_edits.placeholder_ambiguous_long_unique_ratio")
    )
    if not likely_ambiguous:
        return False
    try:
        template = require_prompt("classify_placeholder_text.template")
        max_chars = get_policy_int("text_edits.placeholder_classifier_max_chars")
        result = llm_client.generate_reasoning(template.format(text=cleaned[:max_chars]))
        return bool(result.get("is_placeholder") is True)
    except Exception:
        return False


def rewrite_culture_title_text(original: str, target_culture: str, scene_context: str) -> Optional[str]:
    """Rewrite prominent source-culture title text when Stage 1 context identifies it."""
    original_key = normalize_key(original)
    target_key = normalize_key(target_culture)
    context_key = normalize_key(scene_context)
    if not original_key or not target_key or original_key == target_key:
        return None
    if original_key not in context_key:
        return None
    if len(original_key.split()) != 1:
        return None
    if original.strip().isupper():
        return target_culture.upper()
    return target_culture


def validate_rewrite_constraints(
    original: str, candidate: str, bbox: Optional[List[int]], style: Optional[Dict[str, Any]]
) -> str:
    if is_placeholder_text(original):
        return original
    text = re.sub(r"\s+", " ", (candidate or "").strip())
    if not text:
        return original
    max_chars = estimate_max_chars_for_region(original, bbox=bbox, style=style)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip()
    sizing = get_policy("text_rewrite_sizing")
    if not isinstance(sizing, dict):
        sizing = {}
    min_len = max(
        int(sizing.get("min_absolute_len", 2)),
        int(len(original) * float(sizing.get("min_len_ratio", 0.45))),
    )
    max_len = max(int(len(original) * float(sizing.get("max_len_ratio", 1.55))), min_len)
    if len(text) < min_len:
        return original
    if len(text) > max_len:
        return text[:max_len].rstrip()
    return text


def pick_best_rewrite_candidate(
    original: str, candidates: List[Any], bbox: Optional[List[int]], style: Optional[Dict[str, Any]]
) -> Optional[str]:
    best = None
    best_score = -1e9
    max_chars = estimate_max_chars_for_region(original, bbox=bbox, style=style)
    for c in candidates:
        if not isinstance(c, str):
            continue
        val = validate_rewrite_constraints(original, c, bbox=bbox, style=style)
        len_penalty = abs(len(val) - len(original))
        sizing = get_policy("text_rewrite_sizing")
        overflow_penalty = max(0, len(val) - max_chars) * float(
            (sizing or {}).get("overflow_penalty", 2.5) if isinstance(sizing, dict) else 2.5
        )
        score = -float(len_penalty + overflow_penalty)
        if score > best_score:
            best_score = score
            best = val
    return best
