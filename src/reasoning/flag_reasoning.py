"""
CLIP-confirmed flag substitution (fast path).

Objects tagged by Stage 1 ``clip_flag_detector`` skip LLM object reasoning and
resolve substitution from ``reasoning_knowledge.flag_substitution`` in the KB.
See ``docs/FLAG_TRANSCREATION.md``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

from src.reasoning.edit_region_meta import build_transformation_region_meta
from src.reasoning.kg_reasoning_support import (
    is_actionable_flag_object,
    is_clip_flag_detector_object,
    resolve_flag_substitution,
    should_preserve_in_flag_dominant_scene,
)
from src.reasoning.schemas import Preservation, Transformation

if TYPE_CHECKING:
    from src.reasoning.knowledge_loader import KnowledgeLoader

logger = logging.getLogger(__name__)


def try_flag_dominant_preserve(
    obj: Dict[str, Any],
    scene_graph: Dict[str, Any],
    kg_loader: KnowledgeLoader,
    source_obj_label: str,
) -> Optional[Preservation]:
    """Preserve non-flag regions when KB marks the scene as flag-dominant."""
    preserve, preserve_reason = should_preserve_in_flag_dominant_scene(
        obj, scene_graph, kg_loader
    )
    if not preserve:
        return None
    logger.info("Flag-dominant preserve: %s (KB scene_relations)", source_obj_label)
    return Preservation(original_object=source_obj_label, rationale=preserve_reason)


def try_clip_flag_transformation(
    obj: Dict[str, Any],
    scene_graph: Dict[str, Any],
    kg_loader: KnowledgeLoader,
    target_culture: str,
    source_obj_label: str,
) -> Optional[Transformation]:
    """
    Build a flag transformation for CLIP-confirmed detections, or None if not applicable.
    """
    if not is_clip_flag_detector_object(obj):
        return None
    if not is_actionable_flag_object(obj, scene_graph, kg_loader):
        logger.info(
            "Skipping sub-threshold flag tile: label=%s bbox=%s",
            source_obj_label,
            obj.get("bbox"),
        )
        return None

    source_flag = obj.get("detector_label") or source_obj_label
    flag_plan = resolve_flag_substitution(kg_loader, source_flag, target_culture)
    if not flag_plan:
        return None

    target_flag_label = flag_plan.get("canonical_target_object") or flag_plan["target_object"]
    logger.info(
        "Flag substitution: %s -> %s (KB flag rule, bbox=%s)",
        source_flag,
        target_flag_label,
        obj.get("bbox"),
    )
    region_meta = build_transformation_region_meta(obj, scene_graph)
    return Transformation(
        original_object=source_obj_label,
        original_type=flag_plan.get("original_type", "FLAG"),
        target_object=target_flag_label,
        rationale=flag_plan.get("rationale", ""),
        confidence=float(flag_plan.get("confidence", 0.95)),
        visual_attributes=dict(flag_plan.get("visual_attributes") or {}),
        **region_meta,
    )
