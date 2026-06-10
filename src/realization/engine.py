import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import re

from src.realization.models import EditPlan, ReplaceAction, EditTextAction, AdjustStyleAction
from src.realization.inpaint import get_inpainter, _build_inpaint_prompt
from src.realization.prompt_refiner import refine_inpaint_prompt
from src.realization.prompt_builder import build_prompt
from src.realization.metrics import cultural_score, object_presence_score
from src.realization.config_loader import load_realization_config, section_value
from src.realization.edit_bbox_validation import assess_inpaint_bbox, _bbox_area, union_bbox
from src.realization.policy_config import (
    edit_region_policy_bool,
    edit_region_policy_float,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_REPLACE_AREA_RATIO = 0.45
DEFAULT_SKIP_SCENE_REGION_REPLACE = True
DEFAULT_ALLOW_FULL_FRAME_REPLACE = False


class RealizationEngine:
    """
    The control interface for the Visual Realization stage.
    It takes an Edit-Plan and orchestrates the generation process.
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = load_realization_config(config)
        self._inpainter = get_inpainter(self.config)
        self._quality_gate_config = self.config.get("quality_gate", {})
        self._text_quality_config = self.config.get("text_quality_gate", {})
        self._artifact_gate_config = self.config.get("artifact_gate", {})
        self._clip_components = None
        self._debug_prompt = bool(self.config.get("debug_prompt", False))
        self._run_metrics = {}
        self._validation_config = self.config.get("validation", {})
        self._max_inpaint_prompt_passes = max(1, int(self.config.get("max_inpaint_prompt_passes", 1)))
        self._edit_region_policy = self.config.get("edit_region_policy", {})
        self._last_replace_status = ""
        self._last_replace_reason = ""

    def _artifact_cfg(self, key: str) -> Any:
        return section_value(self.config, "artifact_gate", key)

    def generate(self, plan: EditPlan, input_image_path: str) -> str:
        """
        Executes the Edit-Plan on the input image.
        Returns the path to the generated image (or a mock path if no inpainting was done).
        """
        logger.info("Starting realization for image: %s", input_image_path)
        current_path = input_image_path

        # 1. Global Style Adjustment
        if plan.adjust_style:
            self._adjust_style(plan.adjust_style)

        # 2. Object Replacement (Inpainting) - parallel batches of non-overlapping bboxes
        replacements = list(plan.replace or [])
        replace_stats = {
            "planned": len(plan.replace or []),
            "attempted": len(replacements),
            "succeeded": 0,
            "failed": 0,
            "skipped": 0,
        }
        max_parallel = max(1, int(os.getenv("REALIZATION_MAX_WORKERS", "4")))
        batches = self._build_parallel_batches(current_path, replacements)
        logger.info(
            "Parallel inpaint plan: %d replacements grouped into %d non-overlapping batches (max_workers=%d)",
            len(replacements),
            len(batches),
            max_parallel,
        )
        for batch_idx, batch in enumerate(batches):
            if len(batch) == 1:
                action = batch[0]
                next_path = self._replace_object(current_path, action)
                if next_path and os.path.exists(next_path):
                    replace_stats["succeeded"] += 1
                    if current_path != input_image_path:
                        try:
                            os.remove(current_path)
                        except OSError:
                            pass
                    current_path = next_path
                elif self._last_replace_status == "skipped":
                    replace_stats["skipped"] += 1
                else:
                    replace_stats["failed"] += 1
            else:
                batch_start = time.monotonic()
                results = self._run_batch_parallel(current_path, batch, max_parallel)
                composited = self._composite_batch_results(current_path, results)
                if composited:
                    if current_path != input_image_path:
                        try:
                            os.remove(current_path)
                        except OSError:
                            pass
                    current_path = composited
                for r in results:
                    if r["status"] == "succeeded":
                        replace_stats["succeeded"] += 1
                    elif r["status"] == "skipped":
                        replace_stats["skipped"] += 1
                    else:
                        replace_stats["failed"] += 1
                logger.info(
                    "Batch %d/%d complete: %d actions in %.1fs",
                    batch_idx + 1,
                    len(batches),
                    len(batch),
                    time.monotonic() - batch_start,
                )

        # 3. Text Editing
        for text_edit in plan.edit_text:
            next_path = self._edit_text(current_path, text_edit)
            if next_path and os.path.exists(next_path):
                if current_path != input_image_path:
                    try:
                        os.remove(current_path)
                    except OSError:
                        pass
                current_path = next_path

        # 4. Preservation Checks (Logic to ensure constraints are met)
        self._check_preservation(plan.preserve)

        logger.info("Realization complete.")
        final_image_path = current_path if current_path != input_image_path else input_image_path
        replace_count = len(plan.replace or [])
        edit_text_count = len(plan.edit_text or [])
        has_adjust_style = bool(plan.adjust_style)
        self._run_metrics = {
            "edits_executed": bool(current_path != input_image_path),
            "replace_actions": replace_count,
            "replace_actions_planned": replace_stats["planned"],
            "replace_actions_attempted": replace_stats["attempted"],
            "replace_actions_succeeded": replace_stats["succeeded"],
            "replace_actions_failed": replace_stats["failed"],
            "replace_actions_skipped": replace_stats["skipped"],
            "edit_text_actions": edit_text_count,
            "adjust_style_applied": has_adjust_style,
            "output_image_path": final_image_path,
        }
        logger.info("Realization metrics: %s", self._run_metrics)
        if current_path != input_image_path:
            return current_path
        return ""  # Signal: no real output, use mock overlay

    @staticmethod
    def _bboxes_overlap(a: ReplaceAction, b: ReplaceAction, pad: float = 0.1) -> bool:
        """Check if two replace actions' bboxes overlap (with proportional padding)."""
        ba = a.bbox
        bb = b.bbox
        if not ba or len(ba) < 4 or not bb or len(bb) < 4:
            return False
        aw = max(1, ba[2] - ba[0])
        ah = max(1, ba[3] - ba[1])
        bw = max(1, bb[2] - bb[0])
        bh = max(1, bb[3] - bb[1])
        ax1 = ba[0] - aw * pad
        ay1 = ba[1] - ah * pad
        ax2 = ba[2] + aw * pad
        ay2 = ba[3] + ah * pad
        bx1 = bb[0] - bw * pad
        by1 = bb[1] - bh * pad
        bx2 = bb[2] + bw * pad
        by2 = bb[3] + bh * pad
        return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1

    def _build_parallel_batches(
        self,
        image_path: str,
        replacements: List[ReplaceAction],
    ) -> List[List[ReplaceAction]]:
        """
        Group replacements into batches of non-overlapping bboxes.

        Within each batch, all bboxes are independent and can be inpainted
        in parallel from the same source image.
        """
        if not replacements:
            return []
        batches: List[List[ReplaceAction]] = []
        for action in replacements:
            placed = False
            for batch in batches:
                conflicts = any(self._bboxes_overlap(action, existing) for existing in batch)
                if not conflicts:
                    batch.append(action)
                    placed = True
                    break
            if not placed:
                batches.append([action])
        return batches

    def _run_batch_parallel(
        self,
        image_path: str,
        batch: List[ReplaceAction],
        max_workers: int,
    ) -> List[Dict[str, Any]]:
        """Run all replacements in a batch in parallel, each starting from the same base image."""
        results: List[Dict[str, Any]] = [None] * len(batch)

        def _do_replace(idx: int, action: ReplaceAction) -> Dict[str, Any]:
            path = self._replace_object(image_path, action)
            if path and os.path.exists(path):
                return {"idx": idx, "action": action, "status": "succeeded", "path": path}
            return {"idx": idx, "action": action, "status": "failed", "path": None}

        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(batch)))) as executor:
            futures = {
                executor.submit(_do_replace, idx, action): idx
                for idx, action in enumerate(batch)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    logger.warning("Parallel inpaint failed for batch item %d: %s", idx, exc)
                    results[idx] = {"idx": idx, "action": batch[idx], "status": "failed", "path": None}
        return results

    def _composite_batch_results(
        self,
        base_image_path: str,
        results: List[Dict[str, Any]],
    ) -> Optional[str]:
        """Composite all succeeded batch results onto the base image."""
        from PIL import Image
        succeeded = [r for r in results if r.get("status") == "succeeded" and r.get("path")]
        if not succeeded:
            return None
        base = Image.open(base_image_path).convert("RGB")
        base_arr = np.array(base)
        for r in succeeded:
            action = r["action"]
            bbox = action.bbox
            if not bbox or len(bbox) < 4:
                continue
            try:
                edited = Image.open(r["path"]).convert("RGB")
                edited_arr = np.array(edited)
                x1 = max(0, int(bbox[0]))
                y1 = max(0, int(bbox[1]))
                x2 = min(base_arr.shape[1], int(bbox[2]))
                y2 = min(base_arr.shape[0], int(bbox[3]))
                if x2 > x1 and y2 > y1 and edited_arr.shape[:2] == base_arr.shape[:2]:
                    base_arr[y1:y2, x1:x2] = edited_arr[y1:y2, x1:x2]
            except Exception as exc:
                logger.warning("Composite failed for object_id=%s: %s", action.object_id, exc)
            finally:
                try:
                    os.remove(r["path"])
                except OSError:
                    pass
        result = Image.fromarray(base_arr)
        fd, out_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        result.save(out_path, format="PNG")
        return out_path

    def _adjust_style(self, style: AdjustStyleAction):
        """
        Applies global style adjustments.
        """
        logger.info("Adjusting style: Palette=%s, Motifs=%s, Texture=%s", style.palette, style.motifs, style.texture)
        # Logic to condition the diffusion model on these styles would go here.

    def _replace_object(self, image_path: str, action: ReplaceAction) -> Optional[str]:
        """
        Performs object substitution (inpainting) when bbox is available.
        Returns path to new image if inpainting succeeded, else None.
        """
        self._last_replace_status = "failed"
        self._last_replace_reason = ""
        logger.info("Replacing object %s ('%s') with '%s'", action.object_id, action.original, action.new)
        bbox = self._resolve_edit_bbox(image_path, action)
        if not bbox:
            self._last_replace_status = "skipped"
            self._last_replace_reason = "missing_localized_region"
            logger.debug("No valid localized region for object_id=%s; skipping inpainting", action.object_id)
            return None
        constraints = action.constraints if isinstance(action.constraints, dict) else {}
        constraints = {
            **constraints,
            "original_label": action.original,
            "detector_label": constraints.get("detector_label") or action.original,
        }
        try:
            from PIL import Image
            with Image.open(image_path).convert("RGB") as src_img:
                image_width, image_height = src_img.size
        except Exception:
            image_width, image_height = 0, 0
        bbox_ok, bbox_reason = assess_inpaint_bbox(
            bbox,
            image_width,
            image_height,
            policy=self._edit_region_policy,
            constraints=constraints,
        )
        if not bbox_ok:
            self._last_replace_status = "skipped"
            self._last_replace_reason = bbox_reason or "invalid_edit_bbox"
            logger.warning(
                "Skipping replace action object_id=%s: bbox failed validation (%s, bbox=%s)",
                action.object_id,
                bbox_reason,
                bbox,
            )
            return None
        if self._should_skip_replace_action(image_path, action, bbox):
            self._last_replace_status = "skipped"
            self._last_replace_reason = "edit_region_policy"
            logger.info(
                "Skipping replace action object_id=%s due to edit region policy (bbox=%s)",
                action.object_id,
                bbox,
            )
            return None
        target_culture = self.config.get("target_culture") or "target"
        constraints = action.constraints if isinstance(action.constraints, dict) else {}
        base_prompt, negative = build_prompt(
            original_label=action.original,
            new_label=action.new,
            target_culture=target_culture,
            constraints=constraints,
            bbox=bbox,
        )
        fallback = _build_inpaint_prompt(action.original, action.new, str(target_culture))
        prompt_candidates = [
            base_prompt,
            f"{base_prompt}. Strong cultural fidelity.",
            f"{fallback}. {base_prompt}",
        ][: self._max_inpaint_prompt_passes]
        if self.config.get("use_llm_prompt_refinement"):
            prompt_candidates[0] = refine_inpaint_prompt(
                action.original,
                action.new,
                target_culture,
                prompt_candidates[0],
            )
        for pass_idx, prompt in enumerate(prompt_candidates, start=1):
            if self._debug_prompt:
                logger.info("Stage-3 final prompt for object_id=%s: %s", action.object_id, prompt)
            mask_polygon = self._extract_polygon_from_constraints(constraints)
            use_polygon_mask = edit_region_policy_bool(self.config, "use_polygon_inpaint_mask")
            candidate_path = self._inpainter.inpaint(
                image_path,
                bbox,
                prompt,
                negative_prompt=negative,
                mask_polygon=mask_polygon,
                use_polygon_mask=use_polygon_mask,
            )
            if not candidate_path:
                continue
            if self._fails_generation_artifact_gate(candidate_path, bbox, source_path=image_path):
                logger.warning(
                    "Rejected replacement for object_id=%s because generated bbox looked blank/solid "
                    "(no meaningful pixel change vs source).",
                    action.object_id,
                )
                try:
                    os.remove(candidate_path)
                except OSError:
                    pass
                continue
            if self._fails_local_quality_gate(image_path, candidate_path, bbox):
                logger.warning(
                    "Rejected inpainted replacement for object_id=%s by quality gate (pass=%d).",
                    action.object_id,
                    pass_idx,
                )
                try:
                    os.remove(candidate_path)
                except OSError:
                    pass
                continue
            self._last_replace_status = "succeeded"
            return candidate_path
        self._last_replace_status = "failed"
        self._last_replace_reason = "inpaint_backend_failed"
        return None

    def _measure_bbox_edit_change(
        self,
        src_region: np.ndarray,
        out_region: np.ndarray,
    ) -> Dict[str, float]:
        """Summarize how much a bbox changed after inpainting (robust for large dark regions)."""
        if src_region.shape != out_region.shape or src_region.size == 0:
            return {
                "mean_abs_change": 0.0,
                "changed_pixel_ratio": 0.0,
                "p95_channel_change": 0.0,
                "luma_std_delta": 0.0,
            }
        diff = np.linalg.norm(out_region - src_region, axis=2)
        pixel_threshold = float(self._artifact_cfg("changed_pixel_threshold"))
        src_luma = (
            0.2126 * src_region[:, :, 0]
            + 0.7152 * src_region[:, :, 1]
            + 0.0722 * src_region[:, :, 2]
        )
        out_luma = (
            0.2126 * out_region[:, :, 0]
            + 0.7152 * out_region[:, :, 1]
            + 0.0722 * out_region[:, :, 2]
        )
        return {
            "mean_abs_change": float(np.abs(out_region - src_region).mean()),
            "changed_pixel_ratio": float((diff > pixel_threshold).mean()),
            "p95_channel_change": float(np.percentile(diff, 95)),
            "luma_std_delta": float(out_luma.std() - src_luma.std()),
        }

    def _bbox_edit_has_meaningful_change(self, metrics: Dict[str, float]) -> bool:
        """Return True when any change signal indicates a real localized edit."""
        min_mean = float(self._artifact_cfg("min_mean_abs_change"))
        min_ratio = float(self._artifact_cfg("min_changed_pixel_ratio"))
        min_p95 = float(self._artifact_cfg("min_p95_channel_change"))
        min_std_delta = float(self._artifact_cfg("min_luma_std_delta"))
        return (
            metrics.get("mean_abs_change", 0.0) >= min_mean
            or metrics.get("changed_pixel_ratio", 0.0) >= min_ratio
            or metrics.get("p95_channel_change", 0.0) >= min_p95
            or metrics.get("luma_std_delta", 0.0) >= min_std_delta
        )

    def _fails_generation_artifact_gate(
        self,
        output_path: str,
        bbox: List[int],
        source_path: Optional[str] = None,
    ) -> bool:
        """
        Reject obvious failed generations such as solid black/white bbox patches.

        Uses multiple change signals so large dark illustration regions are not
        rejected when only part of the bbox changed (common for infographic icons).
        """
        if not bool(self._artifact_cfg("enabled")):
            return False
        try:
            from PIL import Image

            out = np.array(Image.open(output_path).convert("RGB"))
            x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
            x1, x2 = max(0, min(x1, x2)), min(out.shape[1], max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(out.shape[0], max(y1, y2))
            if x2 <= x1 or y2 <= y1:
                return False
            region = out[y1:y2, x1:x2].astype(np.float32)
            luminance = (
                0.2126 * region[:, :, 0]
                + 0.7152 * region[:, :, 1]
                + 0.0722 * region[:, :, 2]
            )
            mean_luma = float(luminance.mean())
            std_luma = float(luminance.std())
            dark_threshold = float(self._artifact_cfg("solid_dark_luma"))
            bright_threshold = float(self._artifact_cfg("solid_bright_luma"))
            max_std = float(self._artifact_cfg("solid_max_std"))
            absolute_black_luma = float(self._artifact_cfg("absolute_black_luma"))
            absolute_white_luma = float(self._artifact_cfg("absolute_white_luma"))
            compare_source = bool(self._artifact_cfg("compare_to_source"))

            is_solid = (mean_luma <= dark_threshold or mean_luma >= bright_threshold) and std_luma <= max_std
            if not is_solid:
                return False

            if mean_luma <= absolute_black_luma or mean_luma >= absolute_white_luma:
                logger.info(
                    "Artifact gate reject: near-uniform fill (mean_luma=%.2f, std_luma=%.2f).",
                    mean_luma,
                    std_luma,
                )
                return True

            if compare_source and source_path:
                src = np.array(Image.open(source_path).convert("RGB"))
                sx1, sx2 = max(0, min(x1, x2)), min(src.shape[1], max(x1, x2))
                sy1, sy2 = max(0, min(y1, y2)), min(src.shape[0], max(y1, y2))
                if sx2 > sx1 and sy2 > sy1:
                    src_region = src[sy1:sy2, sx1:sx2].astype(np.float32)
                    out_region = region[: (sy2 - sy1), : (sx2 - sx1)]
                    if src_region.shape == out_region.shape and src_region.size > 0:
                        metrics = self._measure_bbox_edit_change(src_region, out_region)
                        if self._bbox_edit_has_meaningful_change(metrics):
                            logger.info(
                                "Artifact gate allow: edit detected in solid-looking bbox "
                                "(mean_abs_change=%.2f, changed_ratio=%.4f, p95=%.2f, luma_std_delta=%.2f).",
                                metrics["mean_abs_change"],
                                metrics["changed_pixel_ratio"],
                                metrics["p95_channel_change"],
                                metrics["luma_std_delta"],
                            )
                            return False
                        logger.warning(
                            "Artifact gate reject: solid-looking bbox unchanged from source "
                            "(mean_abs_change=%.2f, changed_ratio=%.4f, p95=%.2f, luma_std_delta=%.2f).",
                            metrics["mean_abs_change"],
                            metrics["changed_pixel_ratio"],
                            metrics["p95_channel_change"],
                            metrics["luma_std_delta"],
                        )
                        return True

            return True
        except Exception as e:
            logger.warning("Artifact gate check failed; allowing output. Reason: %s", e)
            return False

    def _resolve_edit_bbox(self, image_path: str, action: ReplaceAction) -> Optional[List[int]]:
        """Resolve localized edit box from refined edit_region, bbox, or polygon."""
        try:
            from PIL import Image
            with Image.open(image_path).convert("RGB") as src_img:
                image_width, image_height = src_img.size
        except Exception as e:
            logger.warning("Could not read image dimensions for object_id=%s: %s", action.object_id, e)
            return None

        constraints = action.constraints if isinstance(action.constraints, dict) else {}
        edit_region = constraints.get("edit_region")
        if isinstance(edit_region, dict):
            refined = self._normalize_bbox(edit_region.get("bbox"), image_width, image_height)
            if refined:
                action_bbox = refined
            else:
                action_bbox = self._normalize_bbox(action.bbox, image_width, image_height)
        else:
            action_bbox = self._normalize_bbox(action.bbox, image_width, image_height)

        polygon = self._extract_polygon_from_constraints(constraints)
        polygon_bbox = self._bbox_from_polygon(polygon, image_width, image_height)
        prefer_tighter = edit_region_policy_bool(self.config, "prefer_polygon_tighter_bbox")
        prefer_full = edit_region_policy_bool(self.config, "prefer_full_object_bbox")
        tighter_ratio = edit_region_policy_float(self.config, "polygon_tighter_area_ratio")
        detector_bbox = None
        if isinstance(edit_region, dict):
            detector_bbox = edit_region.get("source_bbox")
        if not detector_bbox and isinstance(constraints, dict):
            detector_bbox = constraints.get("detector_bbox")
        detector_norm = self._normalize_bbox(detector_bbox, image_width, image_height)

        if polygon_bbox and action_bbox and prefer_tighter:
            if _bbox_area(polygon_bbox) < int(_bbox_area(action_bbox) * tighter_ratio):
                action_bbox = polygon_bbox

        if prefer_full and detector_norm and action_bbox:
            action_bbox = union_bbox(action_bbox, detector_norm)
        elif prefer_full and detector_norm and not action_bbox:
            action_bbox = detector_norm

        if action_bbox:
            return action_bbox
        return polygon_bbox

    def _normalize_bbox(
        self,
        bbox: Optional[List[int]],
        image_width: int,
        image_height: int,
    ) -> Optional[List[int]]:
        if not bbox or len(bbox) < 4:
            return None
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
        except Exception:
            return None
        left = max(0, min(x1, x2))
        right = min(image_width, max(x1, x2))
        top = max(0, min(y1, y2))
        bottom = min(image_height, max(y1, y2))
        if right <= left or bottom <= top:
            return None
        return [left, top, right, bottom]

    def _extract_polygon_from_constraints(self, constraints: Optional[Dict[str, Any]]) -> Optional[List[Any]]:
        if not isinstance(constraints, dict):
            return None
        candidates = [
            constraints.get("polygon"),
            constraints.get("mask_polygon"),
            (constraints.get("segmentation") or {}).get("polygon")
            if isinstance(constraints.get("segmentation"), dict)
            else None,
        ]
        for candidate in candidates:
            if isinstance(candidate, list) and candidate:
                return candidate
        return None

    def _bbox_from_polygon(
        self,
        polygon: Optional[List[Any]],
        image_width: int,
        image_height: int,
    ) -> Optional[List[int]]:
        if not isinstance(polygon, list) or not polygon:
            return None
        xs: List[float] = []
        ys: List[float] = []
        for point in polygon:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                try:
                    xs.append(float(point[0]))
                    ys.append(float(point[1]))
                except Exception:
                    continue
            elif isinstance(point, dict):
                try:
                    xs.append(float(point.get("x")))
                    ys.append(float(point.get("y")))
                except Exception:
                    continue
        if not xs or not ys:
            return None
        derived_bbox = [
            int(round(min(xs))),
            int(round(min(ys))),
            int(round(max(xs))),
            int(round(max(ys))),
        ]
        return self._normalize_bbox(derived_bbox, image_width, image_height)

    def _should_skip_replace_action(self, image_path: str, action: ReplaceAction, bbox: List[int]) -> bool:
        try:
            from PIL import Image
            with Image.open(image_path).convert("RGB") as src_img:
                image_width, image_height = src_img.size
        except Exception:
            return False
        if image_width <= 0 or image_height <= 0:
            return False
        allow_full_frame = edit_region_policy_bool(self.config, "allow_full_frame_replace")
        skip_scene_region = edit_region_policy_bool(self.config, "skip_scene_region_replace")
        max_area_ratio = edit_region_policy_float(self.config, "max_replace_area_ratio")
        bbox_area = float(max(1, bbox[2] - bbox[0]) * max(1, bbox[3] - bbox[1]))
        image_area = float(image_width * image_height)
        area_ratio = bbox_area / image_area if image_area > 0 else 0.0
        is_full_frame = bbox[0] <= 0 and bbox[1] <= 0 and bbox[2] >= image_width and bbox[3] >= image_height
        is_scene_region = "scene region" in (action.original or "").strip().lower()
        if not allow_full_frame and is_full_frame:
            return True
        if skip_scene_region and is_scene_region:
            return True
        return area_ratio > max_area_ratio

    def _edit_text(self, image_path: str, action: EditTextAction) -> Optional[str]:
        """
        Performs text replacement by drawing translated text in the target bbox.
        """
        logger.info("Editing text in %s: '%s' -> '%s'", action.bbox, action.original, action.translated)
        try:
            from PIL import Image
            src_img = Image.open(image_path).convert("RGB")
            source_arr = np.array(src_img)
            x1, y1, x2, y2 = [int(v) for v in action.bbox[:4]]
            x1, x2 = max(0, min(x1, x2)), min(src_img.width, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(src_img.height, max(y1, y2))
            if x2 <= x1 or y2 <= y1:
                return None
            bbox = [x1, y1, x2, y2]

            candidate, fg, bg = self._render_text_candidate(src_img, action, bbox=bbox)
            candidate_arr = np.array(candidate)
            failed, metrics = self._fails_text_quality_gate(source_arr, candidate_arr, bbox, fg, bg)

            final_img = candidate
            if failed:
                size_scale = 1.15 if metrics.get("occupancy_ratio", 0.0) < self._text_quality_min_occupancy() else 0.9
                retry_img, retry_fg, retry_bg = self._render_text_candidate(
                    src_img,
                    action,
                    bbox=bbox,
                    size_scale=size_scale,
                    force_high_contrast=True,
                )
                retry_arr = np.array(retry_img)
                retry_failed, retry_metrics = self._fails_text_quality_gate(
                    source_arr, retry_arr, bbox, retry_fg, retry_bg
                )
                if retry_failed:
                    logger.warning(
                        "Rejected text edit for bbox %s by text quality gate (first=%s, retry=%s).",
                        action.bbox,
                        metrics,
                        retry_metrics,
                    )
                    return None
                final_img = retry_img

            fd, out_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            final_img.save(out_path)
            skip_text_local_gate = bool(self._text_quality_config.get("skip_local_quality_gate", True))
            if (not skip_text_local_gate) and self._fails_local_quality_gate(
                image_path, out_path, bbox, edit_kind="text"
            ):
                logger.warning("Rejected text edit for bbox %s by quality gate.", action.bbox)
                try:
                    os.remove(out_path)
                except OSError:
                    pass
                return None
            return out_path
        except Exception as e:
            logger.warning("Text edit failed for bbox %s: %s", action.bbox, e)
            return None

    def _load_font(self, family: Optional[str], size: int, weight: Optional[str]):
        from PIL import ImageFont
        candidates = self._font_candidates_for_family(family, weight)
        for name in candidates:
            try:
                return ImageFont.truetype(name, size)
            except Exception:
                continue
        return ImageFont.load_default()

    def _render_text_candidate(
        self,
        src_img,
        action: EditTextAction,
        bbox: List[int],
        size_scale: float = 1.0,
        force_high_contrast: bool = False,
    ):
        from PIL import ImageDraw
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        img = src_img.copy()
        draw = ImageDraw.Draw(img)
        style = action.style or {}
        bg = self._as_rgb_tuple(style.get("background_color"), fallback=(245, 245, 245))
        fg = self._as_rgb_tuple(style.get("text_color"), fallback=(20, 20, 20))
        if force_high_contrast:
            fg = self._pick_high_contrast_text_color(bg)
        render_cfg = self.config.get("text_render", {}) if isinstance(self.config.get("text_render"), dict) else {}
        if bool(render_cfg.get("fill_background", False)):
            draw.rectangle([x1, y1, x2, y2], fill=bg)
        text = action.translated.strip() or action.original
        box_h = max(1, y2 - y1)
        src_font_size = int(style.get("font_size", max(12, int(box_h * 0.65))))
        scaled_size = int(max(8, min(72, round(src_font_size * max(0.7, min(1.3, size_scale))))))
        font = self._fit_font_to_box(
            text=text,
            width=(x2 - x1),
            height=(y2 - y1),
            family=style.get("font_family"),
            size=scaled_size,
            weight=style.get("font_weight"),
        )
        tx, ty = self._compute_text_origin(
            draw=draw,
            text=text,
            font=font,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        )
        draw.text((tx, ty), text, fill=fg, font=font)
        return img, fg, bg

    def _as_rgb_tuple(self, value: Any, fallback: tuple) -> tuple:
        if isinstance(value, (list, tuple)) and len(value) >= 3:
            try:
                return (int(value[0]), int(value[1]), int(value[2]))
            except Exception:
                return fallback
        return fallback

    def _pick_high_contrast_text_color(self, background_rgb: tuple) -> tuple:
        black = (10, 10, 10)
        white = (245, 245, 245)
        return white if self._contrast_ratio(white, background_rgb) >= self._contrast_ratio(black, background_rgb) else black

    def _relative_luminance(self, rgb: tuple) -> float:
        def _to_linear(c: float) -> float:
            c = c / 255.0
            return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

        r, g, b = [max(0.0, min(255.0, float(v))) for v in rgb]
        r_l, g_l, b_l = _to_linear(r), _to_linear(g), _to_linear(b)
        return 0.2126 * r_l + 0.7152 * g_l + 0.0722 * b_l

    def _contrast_ratio(self, fg_rgb: tuple, bg_rgb: tuple) -> float:
        l1 = self._relative_luminance(fg_rgb)
        l2 = self._relative_luminance(bg_rgb)
        lighter = max(l1, l2)
        darker = min(l1, l2)
        return float((lighter + 0.05) / (darker + 0.05))

    def _text_quality_min_occupancy(self) -> float:
        return float(self._text_quality_config.get("min_bbox_occupancy", 0.02))

    def _fails_text_quality_gate(
        self,
        source_arr: np.ndarray,
        output_arr: np.ndarray,
        bbox: List[int],
        fg_rgb: tuple,
        bg_rgb: tuple,
    ) -> tuple:
        if not self._text_quality_config.get("enabled", True):
            return False, {}
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        x1, x2 = max(0, min(x1, x2)), min(source_arr.shape[1], max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(source_arr.shape[0], max(y1, y2))
        if x2 <= x1 or y2 <= y1:
            return False, {}
        src_patch = source_arr[y1:y2, x1:x2].astype(np.float32)
        out_patch = output_arr[y1:y2, x1:x2].astype(np.float32)
        diff = np.linalg.norm(out_patch - src_patch, axis=2)
        change_mask = diff > float(self._text_quality_config.get("changed_pixel_threshold", 10.0))
        occupancy_ratio = float(change_mask.mean())
        color_delta = float(np.linalg.norm(np.array(fg_rgb, dtype=np.float32) - np.array(bg_rgb, dtype=np.float32)))
        contrast_ratio = self._contrast_ratio(fg_rgb, bg_rgb)

        min_occ = self._text_quality_min_occupancy()
        max_occ = float(self._text_quality_config.get("max_bbox_occupancy", 0.9))
        min_delta = float(self._text_quality_config.get("min_color_delta", 35.0))
        min_contrast = float(self._text_quality_config.get("min_contrast_ratio", 2.4))
        failed = occupancy_ratio < min_occ or occupancy_ratio > max_occ or color_delta < min_delta or contrast_ratio < min_contrast
        metrics = {
            "occupancy_ratio": round(occupancy_ratio, 4),
            "color_delta": round(color_delta, 2),
            "contrast_ratio": round(float(contrast_ratio), 2),
        }
        return failed, metrics

    def _font_candidates_for_family(self, family: Optional[str], weight: Optional[str]) -> List[str]:
        candidates: List[str] = []
        family_text = (family or "").strip()
        family_lower = family_text.lower()
        is_bold = isinstance(weight, str) and weight.lower() in {"bold", "700", "800", "900"}

        if family_text:
            candidates.append(family_text)
            base_name = os.path.basename(family_text)
            if base_name and base_name not in candidates:
                candidates.append(base_name)

            simple = re.sub(r"[^a-z0-9]", "", family_lower)
            family_map = {
                "arial": ("arial.ttf", "arialbd.ttf"),
                "calibri": ("calibri.ttf", "calibrib.ttf"),
                "segoeui": ("segoeui.ttf", "segoeuib.ttf"),
                "timesnewroman": ("times.ttf", "timesbd.ttf"),
                "verdana": ("verdana.ttf", "verdanab.ttf"),
                "tahoma": ("tahoma.ttf",),
            }
            for key, mapped in family_map.items():
                if key in simple:
                    if is_bold and len(mapped) > 1:
                        candidates.extend([mapped[1], mapped[0]])
                    else:
                        candidates.extend(list(mapped))
                    break

        if is_bold:
            candidates.extend(["arialbd.ttf", "calibrib.ttf", "segoeuib.ttf", "timesbd.ttf", "verdanab.ttf"])
        candidates.extend(["arial.ttf", "calibri.ttf", "segoeui.ttf", "times.ttf", "verdana.ttf"])

        seen = set()
        deduped: List[str] = []
        for name in candidates:
            key = (name or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(name)
        return deduped

    def _fit_font_to_box(
        self,
        text: str,
        width: int,
        height: int,
        family: Optional[str],
        size: int,
        weight: Optional[str],
    ):
        from PIL import Image, ImageDraw
        probe = Image.new("RGB", (max(8, width), max(8, height)), color=(255, 255, 255))
        draw = ImageDraw.Draw(probe)
        target_w = max(4, int(width) - 8)
        target_h = max(4, int(height) - 6)
        min_size = 8
        cur_size = int(max(min_size, size))

        while cur_size >= min_size:
            font = self._load_font(family, cur_size, weight)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = max(1, int(bbox[2] - bbox[0]))
            th = max(1, int(bbox[3] - bbox[1]))
            if tw <= target_w and th <= target_h:
                return font
            cur_size -= 1
        return self._load_font(family, min_size, weight)

    def _compute_text_origin(self, draw, text: str, font, x1: int, y1: int, x2: int, y2: int) -> List[int]:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = max(1, int(bbox[2] - bbox[0]))
        th = max(1, int(bbox[3] - bbox[1]))
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        tx = x1 + max(2, min(width - tw - 2, 4))
        ty = y1 + max(1, (height - th) // 2)
        return [int(tx), int(ty)]

    def _fails_local_quality_gate(
        self,
        source_path: str,
        output_path: str,
        bbox: List[int],
        edit_kind: str = "object",
    ) -> bool:
        """Reject edits if region statistics diverge too much from neighborhood."""
        if not self._quality_gate_config.get("enabled", True):
            return False
        try:
            from PIL import Image
            src = np.array(Image.open(source_path).convert("RGB"))
            out = np.array(Image.open(output_path).convert("RGB"))
            x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
            x1, x2 = max(0, min(x1, x2)), min(src.shape[1], max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(src.shape[0], max(y1, y2))
            if x2 <= x1 or y2 <= y1:
                return False
            region = out[y1:y2, x1:x2].astype(np.float32)
            pad = int(self._quality_gate_config.get("neighborhood_pad_px", 24))
            nx1, ny1 = max(0, x1 - pad), max(0, y1 - pad)
            nx2, ny2 = min(out.shape[1], x2 + pad), min(out.shape[0], y2 + pad)
            hood = out[ny1:ny2, nx1:nx2].astype(np.float32)
            if hood.size == 0 or region.size == 0:
                return False
            region_mean = region.mean(axis=(0, 1))
            hood_mean = hood.mean(axis=(0, 1))
            region_std = region.std(axis=(0, 1))
            hood_std = hood.std(axis=(0, 1))
            mean_dist = float(np.linalg.norm(region_mean - hood_mean))
            std_dist = float(np.linalg.norm(region_std - hood_std))
            if edit_kind == "text":
                max_mean = float(
                    self._quality_gate_config.get(
                        "text_max_mean_distance",
                        self._quality_gate_config.get("max_mean_distance", 95.0) * 1.45,
                    )
                )
                max_std = float(
                    self._quality_gate_config.get(
                        "text_max_std_distance",
                        self._quality_gate_config.get("max_std_distance", 80.0) * 1.35,
                    )
                )
            else:
                max_mean = float(self._quality_gate_config.get("max_mean_distance", 95.0))
                max_std = float(self._quality_gate_config.get("max_std_distance", 80.0))
            if mean_dist > max_mean or std_dist > max_std:
                return True

            use_ssim = bool(self._quality_gate_config.get("use_ssim", True))
            if edit_kind == "text":
                use_ssim = bool(self._quality_gate_config.get("text_use_ssim", False))
            if use_ssim:
                if self._fails_ssim_gate(src, out, x1, y1, x2, y2, nx1, ny1, nx2, ny2):
                    return True

            use_clip_local = bool(self._quality_gate_config.get("use_clip_local", True))
            if edit_kind == "text":
                use_clip_local = bool(self._quality_gate_config.get("text_use_clip_local", False))
            if use_clip_local:
                if self._fails_clip_local_gate(src, out, x1, y1, x2, y2):
                    return True
            return False
        except Exception as e:
            logger.warning("Quality gate check failed; allowing output. Reason: %s", e)
            return False

    def _fails_ssim_gate(self, src, out, x1, y1, x2, y2, nx1, ny1, nx2, ny2) -> bool:
        try:
            from skimage.metrics import structural_similarity as ssim
            src_patch = src[ny1:ny2, nx1:nx2].copy()
            out_patch = out[ny1:ny2, nx1:nx2].copy()
            rx1, ry1 = x1 - nx1, y1 - ny1
            rx2, ry2 = x2 - nx1, y2 - ny1
            src_patch[ry1:ry2, rx1:rx2] = 0
            out_patch[ry1:ry2, rx1:rx2] = 0
            score = ssim(src_patch, out_patch, channel_axis=2, data_range=255)
            min_ssim = float(self._quality_gate_config.get("min_neighborhood_ssim", 0.75))
            return float(score) < min_ssim
        except Exception:
            return False

    def _get_clip_components(self):
        if self._clip_components is not None:
            return self._clip_components
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            model_name = self._quality_gate_config.get("clip_model_name", "openai/clip-vit-base-patch32")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = CLIPModel.from_pretrained(model_name).to(device)
            processor = CLIPProcessor.from_pretrained(model_name)
            self._clip_components = (model, processor, device)
        except Exception:
            self._clip_components = ()
        return self._clip_components

    def _fails_clip_local_gate(self, src, out, x1, y1, x2, y2) -> bool:
        comps = self._get_clip_components()
        if not comps:
            return False
        try:
            import torch
            from PIL import Image
            model, processor, device = comps
            region_out = out[y1:y2, x1:x2]
            pad = int(self._quality_gate_config.get("clip_pad_px", 20))
            nx1, ny1 = max(0, x1 - pad), max(0, y1 - pad)
            nx2, ny2 = min(out.shape[1], x2 + pad), min(out.shape[0], y2 + pad)
            hood_out = out[ny1:ny2, nx1:nx2]
            if region_out.size == 0 or hood_out.size == 0:
                return False
            img_a = Image.fromarray(region_out.astype(np.uint8))
            img_b = Image.fromarray(hood_out.astype(np.uint8))
            inputs = processor(images=[img_a, img_b], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                feats = model.get_image_features(pixel_values=inputs["pixel_values"])
                feats = feats / feats.norm(dim=-1, keepdim=True)
                sim = float((feats[0] * feats[1]).sum().item())
            min_sim = float(self._quality_gate_config.get("min_clip_local_similarity", 0.18))
            return sim < min_sim
        except Exception:
            return False

    def _check_preservation(self, constraints: List[str]):
        """
        Validates that preservation constraints are respected.
        """
        logger.info("Ensuring preservation of: %s", constraints)
        # Logic to verify layout/pose/lighting (e.g., using ControlNet or similar).

    def get_run_metrics(self) -> Dict[str, float]:
        return dict(self._run_metrics)

    def passes_composite_validation(
        self,
        image_path: str,
        target_culture: str,
        target_objects: List[str],
        prompt_scores: Optional[List[float]] = None,
    ) -> bool:
        culture = cultural_score(image_path, target_culture)
        object_score = object_presence_score(image_path, target_objects)
        grounding = float(sum(prompt_scores or [0.0]) / max(1, len(prompt_scores or [0.0])))
        threshold = float(self._validation_config.get("composite_threshold", 1.5))
        composite = culture + object_score + grounding
        logger.info(
            "Composite validation: culture=%.4f object=%.4f grounding=%.4f composite=%.4f threshold=%.4f",
            culture,
            object_score,
            grounding,
            composite,
            threshold,
        )
        return composite >= threshold
