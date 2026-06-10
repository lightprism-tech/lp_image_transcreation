from pathlib import Path

from src.utilities.yaml_prompts import (
    get_prompt as _get_prompt,
    get_prompt_list as _get_prompt_list,
    load_prompts_from_yaml,
)

_PROMPT_FILE = Path(__file__).resolve().parent / "config" / "reasoning.yaml"
_PROMPTS = load_prompts_from_yaml(_PROMPT_FILE)


def get_prompt(path: str, default: str = "") -> str:
    return _get_prompt(_PROMPTS, path, default)


def require_prompt(path: str) -> str:
    """Return a non-empty prompt from reasoning.yaml or raise."""
    value = get_prompt(path)
    if not value.strip():
        raise ValueError(f"Missing required prompt '{path}' in {_PROMPT_FILE}")
    return value


def get_prompt_list(path: str, default: list | None = None) -> list:
    return _get_prompt_list(_PROMPTS, path, default)
