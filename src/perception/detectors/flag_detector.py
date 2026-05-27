"""
Flag detector using CLIP zero-shot classification.

Two-pass approach:
  1. Full-image pre-check: skip scanning if no flag is likely present.
  2. Scan detected object regions + coarse image quadrants for flag regions,
     then classify by country.

Deduplication merges overlapping detections of the same country and caps
total output to avoid flooding downstream reasoning with redundant objects.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from perception.config import settings

logger = logging.getLogger(__name__)

_FLAG_PRESENCE_PROMPTS = [
    "a national country flag",
    "food on a table without any flags",
]

_FLAG_REGION_PRESENCE_PROMPTS = [
    "a national flag on a pole or attached to a surface",
    "a random object that is not a flag",
]

_COUNTRY_FLAG_PROMPTS: Dict[str, str] = {
    "United States": "the flag of the United States of America with stars and stripes",
    "India": "the flag of India with saffron white green and Ashoka Chakra",
    "Japan": "the flag of Japan with a red circle on white",
    "France": "the flag of France blue white red vertical stripes",
    "Italy": "the flag of Italy green white red vertical stripes",
    "Brazil": "the flag of Brazil green with yellow diamond and blue globe",
    "China": "the flag of China red with yellow stars",
    "Germany": "the flag of Germany black red gold horizontal stripes",
    "Australia": "the flag of Australia blue with Union Jack and Southern Cross stars",
    "Egypt": "the flag of Egypt red white black horizontal with golden eagle",
    "Canada": "the flag of Canada red and white with maple leaf",
    "Russia": "the flag of Russia white blue red horizontal stripes",
    "South Africa": "the flag of South Africa with Y-shaped green band",
    "Mexico": "the flag of Mexico green white red vertical with eagle emblem",
    "Argentina": "the flag of Argentina light blue white with sun emblem",
    "Spain": "the flag of Spain red yellow red horizontal with coat of arms",
    "Turkey": "the flag of Turkey red with white crescent and star",
    "Thailand": "the flag of Thailand red white blue horizontal stripes",
    "South Korea": "the flag of South Korea white with red blue yin yang",
    "Greece": "the flag of Greece blue white horizontal stripes with cross",
    "Nigeria": "the flag of Nigeria green white green vertical stripes",
    "Portugal": "the flag of Portugal green red vertical with coat of arms",
    "United Kingdom": "the Union Jack flag of the United Kingdom",
}

_DEFAULT_MAX_FLAGS = 3
_DEFAULT_GRID_TILES = 4


class FlagDetector:
    """Detects national flags in images using CLIP zero-shot classification."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.CLIP_MODEL_NAME
        self._model = None
        self._processor = None
        self._device = None
        cfg = self._load_config()
        self._enabled = cfg.get("enabled", True)
        self._presence_threshold = float(cfg.get("presence_threshold", 0.72))
        self._country_threshold = float(cfg.get("country_threshold", 0.25))
        self._image_threshold = float(cfg.get("image_level_threshold", 0.55))
        self._max_flags = int(cfg.get("max_flags", _DEFAULT_MAX_FLAGS))
        self._grid_enabled = cfg.get("grid_scan_enabled", True)
        self._grid_tiles = int(cfg.get("grid_tiles", _DEFAULT_GRID_TILES))
        self._grid_min_tile_px = int(cfg.get("grid_min_tile_px", 120))
        self._merge_iou = float(cfg.get("merge_iou", 0.3))
        if self._enabled:
            self._load_clip()

    @staticmethod
    def _load_config() -> Dict[str, Any]:
        flag_cfg = getattr(settings, "FLAG_DETECTOR_CONFIG", None)
        if isinstance(flag_cfg, dict):
            return flag_cfg
        return {}

    def _load_clip(self) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = CLIPModel.from_pretrained(self.model_name).to(self._device)
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            logger.info("FlagDetector CLIP loaded: %s on %s", self.model_name, self._device)
        except Exception as exc:
            logger.warning("FlagDetector CLIP unavailable: %s", exc)
            self._model = None
            self._processor = None
            self._device = None

    def _clip_classify(
        self,
        crop: np.ndarray,
        prompts: List[str],
    ) -> List[float]:
        """Run CLIP zero-shot and return softmax probabilities."""
        if self._model is None or self._processor is None:
            return [0.0] * len(prompts)
        try:
            import torch
            from PIL import Image

            pil_img = Image.fromarray(crop.astype(np.uint8))
            inputs = self._processor(
                text=prompts,
                images=pil_img,
                return_tensors="pt",
                padding=True,
            ).to(self._device)
            with torch.no_grad():
                logits = self._model(**inputs).logits_per_image
                probs = logits.softmax(dim=1).cpu().numpy()[0]
            return [float(p) for p in probs]
        except Exception:
            return [0.0] * len(prompts)

    def _image_has_flags(self, image: np.ndarray) -> bool:
        """Quick full-image check to skip detailed scanning when no flag is present."""
        probs = self._clip_classify(image, _FLAG_PRESENCE_PROMPTS)
        flag_prob = probs[0] if probs else 0.0
        logger.info("Flag pre-check: image-level flag score=%.3f (threshold=%.2f)", flag_prob, self._image_threshold)
        return flag_prob >= self._image_threshold

    def _is_flag_region(self, crop: np.ndarray) -> Tuple[bool, float]:
        probs = self._clip_classify(crop, _FLAG_PRESENCE_PROMPTS)
        flag_prob = probs[0] if probs else 0.0
        return flag_prob >= self._presence_threshold, flag_prob

    def _identify_country(self, crop: np.ndarray) -> Tuple[str, float]:
        country_names = list(_COUNTRY_FLAG_PROMPTS.keys())
        prompts = list(_COUNTRY_FLAG_PROMPTS.values())
        probs = self._clip_classify(crop, prompts)
        if not probs:
            return "", 0.0
        idx = int(np.argmax(probs))
        return country_names[idx], probs[idx]

    def _safe_crop(
        self,
        image: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> Optional[np.ndarray]:
        h, w = image.shape[:2]
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 10 or y2 - y1 < 10:
            return None
        return image[y1:y2, x1:x2]

    def _generate_grid_tiles(self, image: np.ndarray) -> List[List[int]]:
        """Generate a small set of non-overlapping quadrant tiles."""
        h, w = image.shape[:2]
        cols = max(1, min(self._grid_tiles, w // self._grid_min_tile_px))
        rows = max(1, min(self._grid_tiles, h // self._grid_min_tile_px))
        tile_w = w // cols
        tile_h = h // rows
        tiles: List[List[int]] = []
        for r in range(rows):
            for c in range(cols):
                x1 = c * tile_w
                y1 = r * tile_h
                x2 = min(w, x1 + tile_w)
                y2 = min(h, y1 + tile_h)
                tiles.append([x1, y1, x2, y2])
        return tiles

    def _is_flag_region_relaxed(self, crop: np.ndarray) -> Tuple[bool, float]:
        """Region-level flag check with relaxed prompts for fallback scanning."""
        probs = self._clip_classify(crop, _FLAG_REGION_PRESENCE_PROMPTS)
        flag_prob = probs[0] if probs else 0.0
        relaxed_threshold = self._presence_threshold * 0.85
        return flag_prob >= relaxed_threshold, flag_prob

    def detect(
        self,
        image: np.ndarray,
        detected_objects: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Detect national flags in the image.

        Returns a deduplicated, capped list of flag detections.
        """
        if not self._enabled or self._model is None:
            return []

        image_has_flags = self._image_has_flags(image)
        if not image_has_flags:
            logger.info(
                "Flag pre-check negative -- will still scan detected object "
                "regions as fallback"
            )

        candidates: List[Tuple[List[int], str]] = []
        for obj in (detected_objects or []):
            bbox = obj.get("bbox", [])
            if len(bbox) < 4:
                continue
            coords = [int(round(float(v))) for v in bbox[:4]]
            candidates.append((coords, "object"))

        if image_has_flags and self._grid_enabled:
            for tile in self._generate_grid_tiles(image):
                candidates.append((tile, "grid"))

        if not candidates:
            return []

        raw_hits: List[Dict[str, Any]] = []
        scanned_regions: List[List[int]] = []

        for coords, source in candidates:
            if self._overlaps_any(coords, scanned_regions, self._merge_iou):
                continue
            crop = self._safe_crop(image, *coords)
            if crop is None:
                continue

            if image_has_flags:
                is_flag, flag_score = self._is_flag_region(crop)
            else:
                is_flag, flag_score = self._is_flag_region_relaxed(crop)
            scanned_regions.append(coords)
            if not is_flag:
                continue

            country, country_score = self._identify_country(crop)
            if not country or country_score < self._country_threshold:
                continue

            raw_hits.append({
                "bbox": coords,
                "label": f"{country} Flag",
                "country": country,
                "confidence": round(min(flag_score, country_score), 4),
                "flag_presence_score": round(flag_score, 4),
                "country_score": round(country_score, 4),
                "source": source,
            })

        for rh in raw_hits:
            logger.debug(
                "Flag raw hit: %s bbox=%s conf=%.3f src=%s",
                rh["country"], rh["bbox"], rh["confidence"], rh["source"],
            )
        results = self._deduplicate_flags(raw_hits)
        results.sort(key=lambda r: r["confidence"], reverse=True)
        results = results[: self._max_flags]

        for r in results:
            logger.info(
                "Flag detected: %s (presence=%.3f, country=%.3f) at %s via %s",
                r["country"],
                r["flag_presence_score"],
                r["country_score"],
                r["bbox"],
                r["source"],
            )
        return results

    def _deduplicate_flags(self, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge overlapping detections of the same country, keeping highest confidence."""
        if not hits:
            return []
        hits_sorted = sorted(hits, key=lambda h: h["confidence"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for hit in hits_sorted:
            dominated = False
            for existing in kept:
                if hit["country"] != existing["country"]:
                    continue
                if self._overlaps_any(hit["bbox"], [existing["bbox"]], self._merge_iou):
                    dominated = True
                    break
            if not dominated:
                kept.append(hit)
        return kept

    @staticmethod
    def _overlaps_any(
        bbox: List[int],
        existing: List[List[int]],
        iou_threshold: float = 0.3,
    ) -> bool:
        for other in existing:
            inter_x1 = max(bbox[0], other[0])
            inter_y1 = max(bbox[1], other[1])
            inter_x2 = min(bbox[2], other[2])
            inter_y2 = min(bbox[3], other[3])
            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            if inter_area <= 0:
                continue
            area_a = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            area_b = max(1, (other[2] - other[0]) * (other[3] - other[1]))
            iou = inter_area / (area_a + area_b - inter_area)
            if iou >= iou_threshold:
                return True
        return False
