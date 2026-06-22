from pathlib import Path

from src.utilities.yaml_prompts import (
    get_prompt as _get_prompt,
    get_prompt_dict as _get_prompt_dict,
    get_prompt_list as _get_prompt_list,
    load_prompts_from_yaml,
)

_PROMPT_FILE = Path(__file__).resolve().parent / "config" / "realization.yaml"
_PROMPTS = load_prompts_from_yaml(_PROMPT_FILE)


def get_prompt(path: str, default: str = "") -> str:
    return _get_prompt(_PROMPTS, path, default)


def require_prompt(path: str) -> str:
    value = get_prompt(path)
    if not str(value).strip():
        raise KeyError(f"Missing required realization prompt: {path}")
    return str(value).strip()


def get_prompt_list(path: str, default: list | None = None) -> list:
    return _get_prompt_list(_PROMPTS, path, default)


def get_prompt_dict(path: str, default: dict | None = None) -> dict:
    return _get_prompt_dict(_PROMPTS, path, default)
