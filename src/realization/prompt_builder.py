from typing import Any, Dict, Tuple

from src.realization.prompt_config import get_prompt, get_prompt_dict, get_prompt_list
from src.reasoning.kg_reasoning_support import is_flag_edit_context


def _visual_defaults() -> Dict[str, str]:
    return {
        str(key): str(value)
        for key, value in get_prompt_dict("prompt_builder.visual_defaults").items()
        if str(value).strip()
    }


def _build_bbox_instruction(
    bbox: list[int],
    constraints: Dict[str, Any],
    source_label: str,
    placement: str,
    size_hint: str,
    is_flag_edit: bool,
) -> str:
    if not isinstance(bbox, list) or len(bbox) < 4:
        return ""

    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    template = get_prompt("prompt_builder.bbox_instruction_template")
    if not template:
        return ""

    visual_defaults = _visual_defaults()
    fallback_label = str(visual_defaults.get("target_object_fallback") or "target object")
    instruction = template.format(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        source_label=source_label.strip() or fallback_label,
    )
    if placement:
        instruction += f" Keep the replacement in the {placement}."
    if size_hint:
        instruction += f" Match a {size_hint} at the same scale as the original object."

    has_polygon = bool(constraints.get("polygon")) or bool(
        (constraints.get("segmentation") or {}).get("polygon")
        if isinstance(constraints.get("segmentation"), dict)
        else False
    )
    if has_polygon:
        instruction += (
            " The inpaint mask follows the object segmentation polygon;"
            " extend replacement through the full masked fabric or surface."
        )

    if is_flag_edit:
        flag_addendum = get_prompt("prompt_builder.flag_bbox_addendum")
        if flag_addendum:
            instruction = f"{instruction} {flag_addendum}"

    return instruction.strip()


def build_prompt(
    original_label: str,
    new_label: str,
    target_culture: str,
    constraints: Dict[str, Any] = None,
    bbox: list[int] | None = None,
) -> Tuple[str, str]:
    constraints = constraints or {}
    visual = constraints.get("visual_attributes") or {}
    scene = constraints.get("scene_adaptation") or {}
    object_type = str(constraints.get("object_type") or "").upper()
    source_label = str(constraints.get("detector_label") or original_label).strip()
    visual_defaults = _visual_defaults()

    shape = str(visual.get("shape") or visual_defaults.get("shape") or "")
    color = str(visual.get("color") or visual_defaults.get("color") or "")
    texture = str(visual.get("texture") or visual_defaults.get("texture") or "")
    context_default = get_prompt("prompt_builder.context_default")
    context = str(visual.get("context") or context_default.format(target_culture=target_culture))

    scene_default = get_prompt("prompt_builder.scene_default")
    scene_name = str(scene.get("scene") or scene_default.format(target_culture=target_culture))
    scene_elements = scene.get("elements") or get_prompt_list("prompt_builder.scene_elements_default")
    scene_lighting = str(scene.get("lighting") or visual_defaults.get("lighting") or "")
    scene_style = str(scene.get("style") or visual_defaults.get("style") or "")
    scene_elements_text = ", ".join(str(x) for x in scene_elements)
    placement = str(constraints.get("placement") or "").strip()
    size_hint = str(constraints.get("size") or "").strip()

    is_flag_edit = is_flag_edit_context(
        object_type=object_type,
        new_label=new_label,
        source_label=source_label,
        detector_label=str(constraints.get("detector_label") or source_label),
        detector_backend=str(constraints.get("detector_backend") or ""),
    )
    bbox_instruction = _build_bbox_instruction(
        bbox=bbox or [],
        constraints=constraints,
        source_label=source_label,
        placement=placement,
        size_hint=size_hint,
        is_flag_edit=is_flag_edit,
    )

    if "scene region" in (original_label or "").lower():
        suffix = get_prompt("prompt_builder.infographic_scene_region_suffix")
        if suffix:
            new_label = f"{new_label}. {suffix.strip()}"

    if is_flag_edit:
        prompt_template = get_prompt("prompt_builder.flag_prompt_template")
        prompt = prompt_template.format(
            source_label=source_label,
            new_label=new_label,
            target_culture=target_culture,
            shape=shape,
            color=color,
            texture=texture,
            context=context,
            bbox_instruction=bbox_instruction,
        )
    else:
        prompt_template = get_prompt("prompt_builder.prompt_template")
        prompt = prompt_template.format(
            original_label=source_label,
            new_label=new_label,
            target_culture=target_culture,
            shape=shape,
            color=color,
            texture=texture,
            context=context,
            scene_name=scene_name,
            scene_elements=scene_elements_text,
            scene_lighting=scene_lighting,
            scene_style=scene_style,
            bbox_instruction=bbox_instruction,
        )
    negative_template = get_prompt("prompt_builder.negative_template")
    negative = negative_template.format(original_label=source_label)
    return prompt, negative
