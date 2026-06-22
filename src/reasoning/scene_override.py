"""Full-frame scene override planning for layout-heavy image types."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from src.reasoning.engine_utils import coerce_positive_int, normalize_key
from src.reasoning.infographic_mode import is_infographic_mode
from src.reasoning.kg_reasoning_support import collect_heuristic_tokens
from src.reasoning.policy_config import (
    get_policy,
    get_policy_bool,
    get_policy_float,
    get_policy_int,
    get_policy_list,
)
from src.reasoning.prompt_config import get_prompt_list
from src.reasoning.schemas import Transformation


def scene_override_allowed_image_types() -> Set[str]:
    return {t.strip().lower() for t in get_policy_list("scene_override_allowed_image_types") if t.strip()}


def scene_override_context_tokens(
    kg_loader=None,
    target_culture: str = "",
) -> Set[str]:
    if kg_loader is not None and get_policy_bool("scene_override_tokens_use_prompt_list"):
        tokens = collect_heuristic_tokens(kg_loader, "scene_override", target_culture)
        if tokens:
            return tokens
    if get_policy_bool("scene_override_tokens_use_prompt_list"):
        return {
            str(t).strip().lower()
            for t in get_prompt_list("tokens.scene_override", [])
            if str(t).strip()
        }
    return {str(get_policy("western_context_token")).strip().lower()}


def scene_mismatch_score(scene_context: str, scene_adaptation: Dict[str, Any]) -> float:
    context = normalize_key(scene_context)
    scene_name = normalize_key(scene_adaptation.get("scene"))
    if not context or not scene_name:
        return 0.0
    context_tokens = set(context.split())
    scene_tokens = set(scene_name.split())
    overlap = len(context_tokens.intersection(scene_tokens))
    union = max(1, len(context_tokens.union(scene_tokens)))
    mismatch = 1.0 - (overlap / union)
    return max(0.0, min(1.0, mismatch))


def needs_scene_override(
    scene_context: str,
    scene_adaptation: Dict[str, Any],
    transformations: List[Transformation],
) -> bool:
    if not transformations:
        return False
    mismatch = scene_mismatch_score(scene_context, scene_adaptation)
    return mismatch >= get_policy_float("scene_mismatch_threshold")


def infer_scene_canvas_size(scene_graph: Dict[str, Any]) -> Tuple[int, int]:
    """Infer canvas dimensions when Stage 1 does not emit explicit width/height."""
    metadata = scene_graph.get("metadata") if isinstance(scene_graph.get("metadata"), dict) else {}
    width = coerce_positive_int(scene_graph.get("width") or metadata.get("width"))
    height = coerce_positive_int(scene_graph.get("height") or metadata.get("height"))
    if width and height:
        return width, height

    max_x = 0.0
    max_y = 0.0

    def collect_bbox(bbox: Any) -> None:
        nonlocal max_x, max_y
        if isinstance(bbox, list) and len(bbox) >= 4:
            try:
                max_x = max(max_x, float(bbox[0]), float(bbox[2]))
                max_y = max(max_y, float(bbox[1]), float(bbox[3]))
            except (TypeError, ValueError):
                return

    def collect_polygon(polygon: Any) -> None:
        nonlocal max_x, max_y
        if not isinstance(polygon, list):
            return
        for point in polygon:
            if isinstance(point, list) and len(point) >= 2:
                try:
                    max_x = max(max_x, float(point[0]))
                    max_y = max(max_y, float(point[1]))
                except (TypeError, ValueError):
                    continue

    for obj in scene_graph.get("objects") or []:
        if not isinstance(obj, dict):
            continue
        collect_bbox(obj.get("bbox"))
        segmentation = obj.get("segmentation")
        if isinstance(segmentation, dict):
            collect_polygon(segmentation.get("polygon"))

    text = scene_graph.get("text") if isinstance(scene_graph.get("text"), dict) else {}
    for collection_name in ("regions", "extracted"):
        for item in text.get(collection_name) or []:
            if not isinstance(item, dict):
                continue
            collect_bbox(item.get("bbox"))
            collect_polygon(item.get("polygon"))

    inferred_width = coerce_positive_int(max_x)
    inferred_height = coerce_positive_int(max_y)
    return (
        inferred_width or get_policy_int("default_canvas_width"),
        inferred_height or get_policy_int("default_canvas_height"),
    )


def build_scene_override_target(
    target_culture: str, scene_adaptation: Optional[Dict[str, Any]] = None
) -> str:
    scene_adaptation = scene_adaptation or {}
    scene_name = str(scene_adaptation.get("scene") or "").strip()
    elements = [
        str(value).strip()
        for value in (scene_adaptation.get("elements") or [])
        if str(value).strip()
    ]
    max_elements = get_policy_int("scene_override.max_elements_in_target")
    details = ", ".join(elements[:max_elements])
    if scene_name and details:
        return str(get_policy("scene_override.target_suffix_with_details")).format(
            target_culture=target_culture, scene_name=scene_name, details=details
        )
    if scene_name:
        return str(get_policy("scene_override.target_suffix_with_scene")).format(
            target_culture=target_culture, scene_name=scene_name
        )
    return str(get_policy("scene_override.target_suffix_default")).format(target_culture=target_culture)


def build_scene_override_region(
    scene_graph: Dict[str, Any],
    target_culture: str,
    scene_adaptation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    width, height = infer_scene_canvas_size(scene_graph)
    target = build_scene_override_target(target_culture, scene_adaptation)
    attrs_cfg = get_policy("scene_override.visual_attributes")
    if not isinstance(attrs_cfg, dict):
        attrs_cfg = {}
    return {
        "object_id": get_policy_int("scene_override_object_id"),
        "original": str(get_policy("scene_override.original_label")),
        "new": target,
        "target": target,
        "bbox": [0, 0, width, height],
        "source": "scene_override",
        "visual_attributes": {
            "shape": str(attrs_cfg.get("shape") or ""),
            "color": str(attrs_cfg.get("color_template") or "").format(target_culture=target_culture),
            "texture": str(attrs_cfg.get("texture") or ""),
            "context": target,
        },
    }


def build_scene_level_transformation(
    target_culture: str,
    scene_adaptation: Dict[str, Any],
    reason: str,
) -> Transformation:
    attrs_cfg = get_policy("scene_override.visual_attributes")
    if not isinstance(attrs_cfg, dict):
        attrs_cfg = {}
    target = str(get_policy("scene_override.environment_target_template")).format(
        target_culture=target_culture
    )
    return Transformation(
        original_object=str(get_policy("scene_override.original_label")),
        original_type="SCENE",
        target_object=target,
        rationale=reason,
        confidence=get_policy_float("scene_override_confidence"),
        visual_attributes={
            "shape": str(attrs_cfg.get("shape") or ""),
            "color": str(attrs_cfg.get("context_palette") or ""),
            "texture": str(attrs_cfg.get("texture") or ""),
            "context": str(scene_adaptation.get("scene") or target),
        },
    )


def allows_full_scene_override(scene_graph: Dict[str, Any], kg_loader=None) -> bool:
    image_type = ((scene_graph.get("image_type") or {}).get("type") or "").strip().lower()
    return image_type in scene_override_allowed_image_types() and is_infographic_mode(
        scene_graph, kg_loader
    )
