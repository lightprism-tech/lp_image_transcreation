"""
Use the project LLM (e.g. Groq/Llama) to refine inpainting prompts.
LLMs are text-only: they do not generate images. They only improve the text
prompt that is sent to the image model (e.g. Stable Diffusion).
"""
import logging
import re

from src.realization.prompt_config import get_prompt_dict, require_prompt

logger = logging.getLogger(__name__)


def _is_culturally_grounded_prompt(prompt: str, new_label: str, target_culture: str) -> bool:
    """
    Ensure generated inpaint prompt explicitly reflects target-culture adaptation.
    """
    text = (prompt or "").strip().lower()
    if not text:
        return False
    validation = get_prompt_dict("prompt_refiner.validation", {})
    min_words = int(validation.get("min_word_count", 8))
    if len(text.split()) < min_words:
        return False
    # Prompt should mention the replacement concept.
    if (new_label or "").strip() and (new_label or "").strip().lower() not in text:
        return False
    # Prompt should carry explicit cultural adaptation signal.
    culture_key = (target_culture or "").strip().lower()
    if culture_key and culture_key not in text:
        cultural_tokens = tuple(
            str(token).strip().lower()
            for token in (validation.get("cultural_signal_tokens") or [])
            if str(token).strip()
        )
        if cultural_tokens and not any(token in text for token in cultural_tokens):
            return False
    banned = tuple(
        str(token).strip().lower()
        for token in (validation.get("banned_tokens") or [])
        if str(token).strip()
    )
    return not any(token in text for token in banned)


def refine_inpaint_prompt(
    original_label: str,
    new_label: str,
    target_culture: str,
    fallback_prompt: str,
) -> str:
    """
    Ask the LLM for a detailed inpainting prompt. Uses LLM_PROVIDER and keys from .env
    (OpenAI, Groq, or Azure: AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT; see scripts/test_api.py).
    Returns fallback_prompt if LLM is unavailable or returns invalid JSON.
    """
    try:
        from src.reasoning.llm_client import LLMClient
    except ImportError:
        logger.debug("LLM client not available; using fallback prompt")
        return fallback_prompt

    client = LLMClient()
    if not getattr(client, "api_key", None):
        logger.debug("No LLM API key; using fallback prompt")
        return fallback_prompt

    template = require_prompt("prompt_refiner.request_template")
    placeholders = get_prompt_dict("prompt_refiner.placeholder_inputs", {})
    user_prompt = template.format(
        target_culture=target_culture,
        original_label=original_label,
        new_label=new_label,
        scene_name=str(placeholders.get("scene_name") or "").strip(),
        shape=str(placeholders.get("shape") or "").strip(),
        color=str(placeholders.get("color") or "").strip(),
        texture=str(placeholders.get("texture") or "").strip(),
    )
    try:
        out = client.generate_reasoning(user_prompt)
        if isinstance(out, dict) and out.get("inpaint_prompt"):
            candidate = re.sub(r"\s+", " ", str(out["inpaint_prompt"]).strip())
            if _is_culturally_grounded_prompt(candidate, new_label, target_culture):
                return candidate
            logger.debug("LLM prompt refinement returned non-grounded prompt; using fallback")
    except Exception as e:
        logger.debug("LLM prompt refinement failed: %s", e)
    return fallback_prompt
