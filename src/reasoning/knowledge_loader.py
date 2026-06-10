import json
import logging
import os
import re
import time
from typing import List, Dict, Optional, Union, Set, Any, Tuple
from src.reasoning.schemas import CulturalNode, CulturalKBEntry, StylePriors, SubstitutionEntry

logger = logging.getLogger(__name__)

_DEFAULT_MAPPINGS_FILENAME = "cultural_mappings.json"


def _summarize_properties_for_log(props: Dict[str, Any], max_chars: int = 240) -> str:
    if not props:
        return "{}"
    compact = {k: v for k, v in props.items() if v not in (None, "", [], {})}
    if not compact:
        return "{}"
    text = json.dumps(compact, default=str, ensure_ascii=True)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _format_hybrid_candidate_score(
    label: str,
    final_score: float,
    prop_scores: Dict[str, float],
    embedding_rank_score: Dict[str, float],
    weights: Dict[str, float],
) -> str:
    parts: List[str] = []
    for key in sorted(weights.keys()):
        if key == "embedding_similarity":
            component = embedding_rank_score.get(label, 0.0)
        else:
            component = float(prop_scores.get(key, 0.0))
        parts.append(f"{key}={component:.2f}")
    return f"{label}:{final_score:.3f}({','.join(parts)})"
_DEFAULT_REL_PART_OF = "PART_OF"
REL_PART_OF = _DEFAULT_REL_PART_OF


def _is_cultural_kb_format(data: dict) -> bool:
    """Detect if the loaded JSON is a cultural KB (culture-keyed entries with substitutions/avoid)."""
    if not data or not isinstance(data, dict):
        return False
    for v in data.values():
        if isinstance(v, dict) and ("substitutions" in v or "avoid" in v):
            return True
    return False


class KnowledgeLoader:
    """
    Loads either (1) a Cultural Knowledge Base K(c) with per-culture entries
    (substitutions, avoid, style_priors, sensitivity_notes) or (2) a legacy
    knowledge graph (nodes/edges). Provides a unified interface for the
    reasoning engine.
    """
    def __init__(self, graph_path: str):
        self.graph_path = graph_path
        self.nodes: Dict[str, Dict] = {}
        self._node_to_country: Dict[str, str] = {}
        self._country_type_index: Dict[str, Dict[str, List[Dict]]] = {}
        self._scope_type_index: Dict[str, Dict[str, List[Dict]]] = {}
        self._scope_children: Dict[str, List[str]] = {}
        self._cultural_kb: Dict[str, CulturalKBEntry] = {}
        self._is_kb_format = False
        self._label_to_type: Dict[str, str] = {}
        self._preferred_substitutions: List[Dict[str, str]] = []
        self._demo_preferred_substitutions: List[Dict[str, str]] = []
        self._approved_mappings: List[Dict[str, Any]] = []
        self._source_property_inference: Dict[str, Dict[str, Any]] = {}
        self._substitution_rules: List[Dict[str, Any]] = []
        self._visual_attributes_by_label: Dict[str, Dict[str, str]] = {}
        self._culture_avoid: Dict[str, List[str]] = {}
        self._cultural_types: Set[str] = set()
        self._embedding_components = None
        self._label_graph_embeddings: Dict[str, List[float]] = {}
        self._label_graph_embedding_views: Dict[str, Dict[str, List[float]]] = {}
        self._label_embedding_text: Dict[str, str] = {}
        self._label_embedding_views_text: Dict[str, Dict[str, str]] = {}
        self._embedding_profiles: Dict[str, Any] = {}
        self._graph_embedding_model: Optional[str] = None
        self._graph_embeddings_meta: Dict[str, Any] = {}
        self._graph_knowledge: Dict[str, Any] = {}
        self._part_of: Dict[str, str] = {}
        self._visual_inference: Dict[str, Any] = {}
        self._scene_inference: Dict[str, Any] = {}
        self._compound_label_config: Dict[str, Any] = {}
        self._cross_culture_clothing: Dict[str, Any] = {}
        self._cross_culture_apparel_mappings: List[Dict[str, Any]] = []
        self._reasoning_knowledge: Dict[str, Any] = {}
        self._label_aliases: Dict[str, str] = {}
        self._mappings_filename = _DEFAULT_MAPPINGS_FILENAME
        self._rel_part_of = _DEFAULT_REL_PART_OF

        init_start = time.monotonic()
        self._load(graph_path)
        logger.info("KG graph load took %.2fs", time.monotonic() - init_start)
        t = time.monotonic()
        self._load_cultural_mappings(graph_path)
        logger.info("Cultural mappings load took %.2fs", time.monotonic() - t)
        t = time.monotonic()
        self._load_embedding_profiles(graph_path)
        logger.info("Embedding profiles load took %.2fs", time.monotonic() - t)
        t = time.monotonic()
        self._load_embedding_sidecar(graph_path)
        logger.info("Embedding sidecar load took %.2fs", time.monotonic() - t)
        logger.info("KnowledgeLoader init total %.2fs", time.monotonic() - init_start)

    def _load(self, path: str) -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            logger.error("Knowledge file not found: %s", path)
            raise
        except json.JSONDecodeError:
            logger.error("Invalid JSON in knowledge file: %s", path)
            raise

        if _is_cultural_kb_format(data):
            self._is_kb_format = True
            for culture_key, entry in data.items():
                if isinstance(entry, dict):
                    subs_raw = entry.get("substitutions", {})
                    substitutions = {}
                    for cls, lst in subs_raw.items():
                        if isinstance(lst, list):
                            substitutions[cls] = [SubstitutionEntry(**x) for x in lst]
                        else:
                            substitutions[cls] = []
                    sp = entry.get("style_priors")
                    style_priors = StylePriors(**sp) if isinstance(sp, dict) else None
                    self._cultural_kb[culture_key] = CulturalKBEntry(
                        culture=entry.get("culture", culture_key),
                        substitutions=substitutions,
                        avoid=entry.get("avoid", []),
                        style_priors=style_priors,
                        sensitivity_notes=entry.get("sensitivity_notes", []),
                    )
            logger.info("Loaded Cultural KB: %d culture(s).", len(self._cultural_kb))
        else:
            self._load_graph_data(data)

    def _load_cultural_mappings(self, graph_path: str) -> None:
        """
        Load transcreation mappings from cultural_mappings.json.
        Graph-embedded label_to_type is kept; rules/visual/avoid always merge from the sidecar file.
        """
        mappings_path = os.path.join(os.path.dirname(graph_path), self._mappings_filename)
        if not os.path.isfile(mappings_path):
            logger.debug("No cultural mappings file at %s; using empty mappings.", mappings_path)
            return
        try:
            with open(mappings_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not self._label_to_type:
                self._label_to_type = {
                    k.lower(): v for k, v in (data.get("label_to_type") or {}).items()
                }
            if not self._preferred_substitutions:
                self._preferred_substitutions = data.get("preferred_substitutions") or []
            self._demo_preferred_substitutions = list(
                data.get("demo_preferred_substitutions") or []
            )
            self._substitution_rules = data.get("substitution_rules") or []
            self._approved_mappings = list(data.get("approved_mappings") or [])
            raw_source_props = data.get("source_property_inference") or {}
            if isinstance(raw_source_props, dict):
                self._source_property_inference = {
                    str(k).strip().lower(): dict(v)
                    for k, v in raw_source_props.items()
                    if isinstance(v, dict) and str(k).strip()
                }
            self._merge_legacy_preferred_into_approved()
            raw_visual = data.get("visual_attributes_by_label") or {}
            self._visual_attributes_by_label = {
                str(k).strip(): dict(v)
                for k, v in raw_visual.items()
                if isinstance(v, dict) and str(k).strip()
            }
            raw_avoid = data.get("culture_avoid") or {}
            self._culture_avoid = {
                str(k).strip(): list(v)
                for k, v in raw_avoid.items()
                if isinstance(v, list) and str(k).strip()
            }
            knowledge_meta = data.get("knowledge") or {}
            if isinstance(knowledge_meta, dict):
                filename = str(knowledge_meta.get("mappings_filename") or "").strip()
                if filename:
                    self._mappings_filename = filename
                relation = str(knowledge_meta.get("relation_part_of") or "").strip()
                if relation:
                    self._rel_part_of = relation
            raw_visual_inf = data.get("visual_inference") or {}
            if isinstance(raw_visual_inf, dict):
                self._visual_inference = raw_visual_inf
            raw_scene_inf = data.get("scene_inference") or {}
            if isinstance(raw_scene_inf, dict):
                self._scene_inference = raw_scene_inf
            raw_compound = data.get("compound_label_resolution") or {}
            if isinstance(raw_compound, dict):
                self._compound_label_config = raw_compound
            raw_apparel_mappings = data.get("cross_culture_apparel_mappings")
            if isinstance(raw_apparel_mappings, list):
                self._cross_culture_apparel_mappings = [
                    dict(entry) for entry in raw_apparel_mappings if isinstance(entry, dict)
                ]
            raw_cross_clothing = data.get("cross_culture_clothing") or {}
            if isinstance(raw_cross_clothing, dict) and raw_cross_clothing:
                self._cross_culture_clothing = raw_cross_clothing
                if not self._cross_culture_apparel_mappings:
                    self._cross_culture_apparel_mappings = [raw_cross_clothing]
            raw_reasoning = data.get("reasoning_knowledge") or {}
            if isinstance(raw_reasoning, dict):
                self._reasoning_knowledge = raw_reasoning
            raw_aliases = data.get("label_aliases") or {}
            if isinstance(raw_aliases, dict):
                self._label_aliases = {
                    str(k).strip(): str(v).strip()
                    for k, v in raw_aliases.items()
                    if str(k).strip() and str(v).strip()
                }
            logger.info(
                "Loaded cultural mappings from file: %d label_to_type, %d preferred_substitutions, "
                "%d substitution_rules, %d approved_mappings, %d visual overrides.",
                len(self._label_to_type),
                len(self._preferred_substitutions),
                len(self._substitution_rules),
                len(self._approved_mappings),
                len(self._visual_attributes_by_label),
            )
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not load cultural mappings from %s: %s", mappings_path, e)

    def _load_embedding_profiles(self, graph_path: str) -> None:
        kb_dir = os.path.dirname(os.path.abspath(graph_path))
        repo_root = os.path.abspath(os.path.join(kb_dir, "..", ".."))
        candidates = [
            os.path.join(kb_dir, "embedding_profiles.json"),
            os.path.join(repo_root, "scripts", "knowledge_graph", "embedding_profiles.json"),
            os.path.join("/app", "scripts", "knowledge_graph", "embedding_profiles.json"),
        ]
        for path in candidates:
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    self._embedding_profiles = json.load(handle) or {}
                logger.info("Loaded embedding profiles from %s", path)
                return
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not load embedding profiles from %s: %s", path, exc)

    def _load_embedding_sidecar(self, graph_path: str) -> None:
        """Load precomputed vectors from .npz sidecar (skips if inline JSON vectors exist)."""
        if self._label_graph_embedding_views:
            return
        from src.reasoning.kg_embedding_store import load_embedding_sidecar, view_names

        meta, by_node_id = load_embedding_sidecar(
            graph_path,
            graph_knowledge=self._graph_knowledge,
        )
        active_views = view_names(
            embedding_meta=meta or self._graph_embeddings_meta,
            graph_knowledge=self._graph_knowledge,
        )
        if not by_node_id:
            return
        import numpy as np

        if isinstance(meta, dict):
            model_name = str(meta.get("model") or "").strip()
            if model_name:
                self._graph_embedding_model = model_name
        loaded = 0
        for node_id, views in by_node_id.items():
            node = self.nodes.get(node_id)
            if not node:
                continue
            label = str(node.get("label") or "").strip().lower()
            if not label:
                continue
            self._label_graph_embedding_views[label] = views
            view_rows = [views[v] for v in active_views if v in views]
            if view_rows:
                self._label_graph_embeddings[label] = np.mean(
                    np.stack(view_rows, axis=0), axis=0
                ).astype(np.float32)
            loaded += 1
        logger.info(
            "Loaded embedding sidecar for %d nodes (schema=%s).",
            loaded,
            (meta or {}).get("schema", "kg_embedding_sidecar_v1"),
        )

    def get_cultural_types(self) -> Set[str]:
        """Return set of types in the KG that are culture-related (have per-country attributes). Excludes COUNTRY."""
        return set(self._cultural_types)

    def get_label_to_type(self) -> Dict[str, str]:
        """Return label -> cultural type mapping from KB (e.g. bicycle -> SPORT)."""
        return dict(self._label_to_type)

    def get_compound_label_config(self) -> Dict[str, Any]:
        """Compound-label rules from cultural_mappings.json / graph knowledge."""
        return dict(self._compound_label_config or {})

    def get_cross_culture_apparel_mappings(self) -> List[Dict[str, Any]]:
        return [dict(entry) for entry in self._cross_culture_apparel_mappings if isinstance(entry, dict)]

    def get_cross_culture_clothing(self, target_culture: str = "") -> Dict[str, Any]:
        """Apparel mapping block for a target culture (e.g. Japan kimono -> India saree)."""
        culture_norm = str(target_culture or "").strip().lower()
        if culture_norm:
            for entry in self._cross_culture_apparel_mappings:
                entry_culture = str(entry.get("target_culture") or "").strip().lower()
                if entry_culture == culture_norm:
                    return dict(entry)
        if self._cross_culture_apparel_mappings:
            return dict(self._cross_culture_apparel_mappings[0])
        return dict(self._cross_culture_clothing or {})

    def get_cross_culture_source_tokens(self) -> Set[str]:
        tokens: Set[str] = set()
        for entry in self._cross_culture_apparel_mappings:
            for token in entry.get("source_tokens") or []:
                text = str(token).strip().lower()
                if text:
                    tokens.add(text)
        if not tokens and isinstance(self._cross_culture_clothing, dict):
            for token in self._cross_culture_clothing.get("source_tokens") or []:
                text = str(token).strip().lower()
                if text:
                    tokens.add(text)
        return tokens

    def get_reasoning_knowledge(self) -> Dict[str, Any]:
        """Prompt fragments, flag rules, and explicit type cues from cultural_mappings / graph."""
        return dict(self._reasoning_knowledge or {})

    def get_all_labels(self) -> List[str]:
        """Return all unique known labels from graph nodes and mapping keys."""
        labels: List[str] = []
        seen = set()
        for node in self.nodes.values():
            label = str(node.get("label") or "").strip()
            if not label:
                continue
            key = label.lower()
            if key in seen:
                continue
            seen.add(key)
            labels.append(label)
        for label in self._label_to_type.keys():
            key = str(label or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            labels.append(str(label).strip())
        return labels

    def get_transcreation_candidates(
        self,
        signal_text: str,
        obj_type: str,
        target_culture: str,
    ) -> List[str]:
        """
        Match token-based substitution rules from cultural_mappings.json.
        Returns grounded target labels for the target culture.
        """
        if not self._substitution_rules or not signal_text:
            return []
        tokens = {
            t
            for t in re.sub(r"[^a-z0-9]+", " ", signal_text.lower()).split()
            if len(t) > 1
        }
        if not tokens:
            return []
        culture_lower = (target_culture or "").lower()
        obj_type_upper = str(obj_type or "").upper()
        matched: List[str] = []
        seen = set()
        for rule in self._substitution_rules:
            if not isinstance(rule, dict):
                continue
            if (rule.get("target_culture") or "").lower() != culture_lower:
                continue
            rule_type = str(rule.get("source_type") or "").upper()
            if rule_type and rule_type != obj_type_upper:
                continue
            rule_tokens = {
                str(t).strip().lower()
                for t in (rule.get("source_tokens") or [])
                if str(t).strip()
            }
            if not rule_tokens:
                continue
            try:
                min_overlap = int(rule.get("min_token_overlap", 1))
            except (TypeError, ValueError):
                min_overlap = 1
            if len(tokens.intersection(rule_tokens)) < min_overlap:
                continue
            for target in rule.get("targets") or []:
                label = str(target).strip()
                key = label.lower()
                if not label or key in seen:
                    continue
                node = self.find_node(label)
                if node:
                    seen.add(key)
                    matched.append(node.label)
        return matched

    def _lookup_preferred_in_entries(
        self,
        object_label: str,
        target_culture: str,
        entries: List[Dict[str, str]],
    ) -> Optional[str]:
        obj_lower = (object_label or "").lower()
        culture_lower = (target_culture or "").lower()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if (entry.get("object_label") or "").lower() == obj_lower and (
                entry.get("target_culture") or ""
            ).lower() == culture_lower:
                target = entry.get("target_object")
                return str(target).strip() if target else None
        return None

    def get_preferred_substitution(
        self,
        object_label: str,
        target_culture: str,
        *,
        include_approved: bool = True,
        include_demo_hints: bool = False,
    ) -> Optional[str]:
        """Return a soft ranking hint for (object_label, target_culture), or None."""
        if include_approved:
            approved = self.find_approved_mapping(
                object_label, target_culture, scene_context=""
            )
            if approved and approved.get("auto_apply"):
                target = approved.get("target_element") or approved.get("target_object")
                if target:
                    return str(target).strip()
        preferred = self._lookup_preferred_in_entries(
            object_label, target_culture, self._preferred_substitutions
        )
        if preferred:
            return preferred
        if include_demo_hints:
            return self._lookup_preferred_in_entries(
                object_label, target_culture, self._demo_preferred_substitutions
            )
        return None

    def _legacy_preferred_confidence(self) -> Optional[float]:
        raw = (self._reasoning_knowledge or {}).get("legacy_preferred_confidence")
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _merge_legacy_preferred_into_approved(self) -> None:
        legacy_confidence = self._legacy_preferred_confidence()
        if legacy_confidence is None:
            logger.warning(
                "legacy_preferred_confidence missing from reasoning_knowledge; "
                "skipping legacy preferred -> approved merge"
            )
            return
        existing = {
            (
                str(m.get("source_element") or m.get("object_label") or "").lower(),
                str(m.get("target_country") or m.get("target_culture") or "").lower(),
            )
            for m in self._approved_mappings
            if isinstance(m, dict)
        }
        for entry in self._preferred_substitutions:
            if not isinstance(entry, dict):
                continue
            source = str(entry.get("object_label") or "").strip()
            target_country = str(entry.get("target_culture") or "").strip()
            target_element = str(entry.get("target_object") or "").strip()
            if not source or not target_country or not target_element:
                continue
            key = (source.lower(), target_country.lower())
            if key in existing:
                continue
            self._approved_mappings.append(
                {
                    "id": f"legacy_preferred_{source.lower()}_{target_country.lower()}",
                    "source_element": source,
                    "target_element": target_element,
                    "target_country": target_country,
                    "mapping_level": "object",
                    "review_status": "approved",
                    "auto_apply": True,
                    "risk_level": "low",
                    "confidence": legacy_confidence,
                }
            )
            existing.add(key)

    @staticmethod
    def _normalize_tokens(text: str) -> Set[str]:
        return {
            t
            for t in re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split()
            if len(t) > 1
        }

    @staticmethod
    def _normalize_property_token(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", (value or "").lower())

    def _context_matches(self, mapping: Dict[str, Any], scene_context: str) -> bool:
        scene_lower = (scene_context or "").lower()
        scene_tokens = self._normalize_tokens(scene_context)
        invalid = mapping.get("invalid_contexts") or []
        for ctx in invalid:
            ctx_text = str(ctx or "").strip().lower()
            if not ctx_text:
                continue
            ctx_norm = ctx_text.replace("_", " ")
            if ctx_norm in scene_lower or ctx_text.replace("_", "") in scene_tokens:
                return False
        valid = mapping.get("valid_contexts") or []
        if not valid:
            return True
        for ctx in valid:
            ctx_text = str(ctx or "").strip().lower()
            if not ctx_text:
                continue
            ctx_norm = ctx_text.replace("_", " ")
            if ctx_norm in scene_lower or ctx_text.replace("_", "") in scene_tokens:
                return True
        return False

    def find_approved_mapping(
        self,
        object_label: str,
        target_culture: str,
        scene_context: str = "",
        obj_type: str = "",
        *,
        is_person_region: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Return the best approved mapping for (source label, target culture, scene context).
        Uses compound-label scoring so clothing cues beat partial symbol noise (e.g. araffe_*).
        """
        try:
            from src.reasoning.policy_config import get_policy_bool

            if not get_policy_bool("approved_mapping.enabled"):
                return None
        except KeyError:
            pass

        culture_lower = (target_culture or "").lower()
        eligible: List[Dict[str, Any]] = []
        for mapping in self._approved_mappings:
            if not isinstance(mapping, dict):
                continue
            target_country = str(
                mapping.get("target_country") or mapping.get("target_culture") or ""
            ).lower()
            if target_country and target_country != culture_lower:
                continue
            if not self._context_matches(mapping, scene_context):
                continue
            eligible.append(mapping)

        if not eligible:
            return None

        from src.reasoning.compound_label import pick_best_approved_mapping

        return pick_best_approved_mapping(
            object_label,
            eligible,
            obj_type=obj_type,
            is_person_region=is_person_region,
            find_node=self.find_node,
            kg_loader=self,
        )

    def get_transcreation_properties(
        self, label: str, culture_name: Optional[str] = None
    ) -> Dict[str, Any]:
        item = self.get_item_by_label(label, culture_name=culture_name) or {}
        props = item.get("transcreation_properties")
        return dict(props) if isinstance(props, dict) else {}

    def _resolve_embedding_profile_key(self, label: str) -> Optional[str]:
        from src.reasoning.embedding_text import normalize_alias_key

        aliases = self._embedding_profiles.get("aliases") or {}
        if not isinstance(aliases, dict):
            return None
        key = normalize_alias_key(label)
        profile_key = aliases.get(key)
        if profile_key:
            return str(profile_key)
        compact = key.replace(" ", "_")
        profiles = self._embedding_profiles.get("profiles") or {}
        if compact in profiles:
            return compact
        return None

    def get_embedding_views_text(
        self, label: str, culture_name: Optional[str] = None
    ) -> Dict[str, str]:
        """Return semantic / visual / functional embedding passages for a label."""
        from src.reasoning.embedding_text import synthesize_embedding_views

        key = str(label or "").strip().lower()
        if not key:
            return {}
        cached = self._label_embedding_views_text.get(key)
        if cached:
            return dict(cached)
        item = self.get_item_by_label(label, culture_name=culture_name) or {}
        raw_views = item.get("embedding_views_text")
        if isinstance(raw_views, dict) and raw_views:
            views = {str(k): str(v) for k, v in raw_views.items() if str(v).strip()}
            self._label_embedding_views_text[key] = views
            return views
        profile_key = self._resolve_embedding_profile_key(label)
        profiles = self._embedding_profiles.get("profiles") or {}
        profile_views = profiles.get(profile_key) if profile_key else None
        props = self.get_transcreation_properties(label, culture_name=culture_name)
        visual_attrs = self._visual_attributes_by_label.get(str(label).strip())
        views = synthesize_embedding_views(
            label,
            props=props,
            visual_attrs=visual_attrs if isinstance(visual_attrs, dict) else None,
            profile_views=profile_views if isinstance(profile_views, dict) else None,
        )
        self._label_embedding_views_text[key] = views
        return views

    def get_embedding_text(self, label: str, culture_name: Optional[str] = None) -> str:
        """Return combined embedding text for a catalog label."""
        from src.reasoning.embedding_text import combined_embedding_text

        key = str(label or "").strip().lower()
        if not key:
            return ""
        cached = self._label_embedding_text.get(key)
        if cached:
            return cached
        views = self.get_embedding_views_text(label, culture_name=culture_name)
        if views:
            text = combined_embedding_text(views)
            self._label_embedding_text[key] = text
            return text
        item = self.get_item_by_label(label, culture_name=culture_name) or {}
        text = str(item.get("embedding_text") or "").strip()
        if text:
            self._label_embedding_text[key] = text
            return text
        return str(label).strip()

    def build_query_embedding_views(
        self,
        object_label: str,
        source_properties: Optional[Dict[str, Any]] = None,
        scene_context: str = "",
    ) -> Dict[str, str]:
        """Compose multi-view query passages aligned with stored candidate embeddings."""
        from src.reasoning.embedding_text import synthesize_embedding_views

        props = source_properties
        if props is None:
            props = self.infer_source_properties(object_label, "", scene_context=scene_context)
        profile_key = self._resolve_embedding_profile_key(object_label)
        profiles = self._embedding_profiles.get("profiles") or {}
        profile_views = profiles.get(profile_key) if profile_key else None
        views = synthesize_embedding_views(
            object_label,
            props=props,
            profile_views=profile_views if isinstance(profile_views, dict) else None,
        )
        if scene_context:
            scene_suffix = f"scene: {scene_context}"
            for view_name in list(views.keys()):
                views[view_name] = f"{views[view_name]}. {scene_suffix}".strip()
        return views

    def build_query_embedding_text(
        self,
        object_label: str,
        source_properties: Optional[Dict[str, Any]] = None,
        scene_context: str = "",
    ) -> str:
        """Compose a rich query string for hybrid embedding ranking."""
        from src.reasoning.embedding_text import combined_embedding_text

        views = self.build_query_embedding_views(
            object_label,
            source_properties=source_properties,
            scene_context=scene_context,
        )
        if views:
            return combined_embedding_text(views)
        return str(object_label or "").strip()

    def infer_source_properties(
        self,
        object_label: str,
        obj_type: str,
        scene_context: str = "",
    ) -> Dict[str, Any]:
        label_lower = (object_label or "").strip().lower()
        props = dict(self.get_transcreation_properties(object_label))
        if not props:
            for key, inferred in self._source_property_inference.items():
                if key in label_lower or label_lower in key:
                    props.update(inferred)
                    break
        if not props:
            tokens = self._normalize_tokens(object_label)
            for key, inferred in self._source_property_inference.items():
                key_tokens = self._normalize_tokens(key)
                if tokens.intersection(key_tokens):
                    props.update(inferred)
                    break
        if obj_type and not props.get("category"):
            props["category"] = obj_type.title()
        scene_tokens = self._normalize_tokens(scene_context)
        if scene_tokens and "contexts" not in props:
            inferred_contexts = []
            if scene_tokens.intersection({"street", "vendor", "cart", "stall"}):
                inferred_contexts.append("street_food")
            if scene_tokens.intersection({"festival", "celebration", "wedding"}):
                inferred_contexts.append("festival")
            if scene_tokens.intersection({"casual", "fast", "youth"}):
                inferred_contexts.append("casual_meal")
            if inferred_contexts:
                props["contexts"] = inferred_contexts
        return props

    def filter_candidates_by_properties(
        self,
        candidate_labels: List[str],
        source_properties: Dict[str, Any],
        target_culture: str,
        scene_context: str = "",
    ) -> List[str]:
        if not candidate_labels or not source_properties:
            return candidate_labels
        try:
            from src.reasoning.policy_config import get_policy_bool

            if not get_policy_bool("hybrid_candidate_ranking.property_hard_filter_enabled"):
                return candidate_labels
        except KeyError:
            pass

        source_role = self._normalize_property_token(str(source_properties.get("meal_role") or ""))
        source_format = self._normalize_property_token(str(source_properties.get("format") or ""))
        from src.reasoning.kg_settings import meal_role_filter_config

        meal_cfg = meal_role_filter_config(self._graph_knowledge)
        standalone_roles = {
            self._normalize_property_token(str(r))
            for r in (meal_cfg.get("standalone_roles") or [])
            if str(r).strip()
        }
        component_roles = {
            self._normalize_property_token(str(r))
            for r in (meal_cfg.get("component_roles") or [])
            if str(r).strip()
        }
        block_flatbread = bool(meal_cfg.get("block_handheld_flatbread_component", True))

        filtered: List[str] = []
        for label in candidate_labels:
            cand_props = self.get_transcreation_properties(label, culture_name=target_culture)
            if not cand_props:
                filtered.append(label)
                continue
            cand_role = self._normalize_property_token(str(cand_props.get("meal_role") or ""))
            cand_format = self._normalize_property_token(str(cand_props.get("format") or ""))
            if source_role in standalone_roles and cand_role in component_roles:
                continue
            if (
                block_flatbread
                and source_format == "handheld"
                and cand_format == "flatbread"
                and cand_role in component_roles
            ):
                continue
            filtered.append(label)
        return filtered or candidate_labels

    def score_candidate_properties(
        self,
        source_properties: Dict[str, Any],
        candidate_label: str,
        target_culture: str,
        scene_context: str = "",
    ) -> Dict[str, float]:
        from src.reasoning.kg_settings import property_scoring_defaults

        scoring = property_scoring_defaults(self._graph_knowledge)
        neutral = float(scoring.get("neutral_score", 0.5))
        empty_overlap = float(scoring.get("empty_overlap_score", neutral))
        scene_boost = float(scoring.get("context_scene_match_boost", 0.85))
        token_boost = float(scoring.get("context_token_match_boost", 0.8))
        rel_with_props = float(scoring.get("cultural_relevance_with_props", 1.0))
        rel_without_props = float(scoring.get("cultural_relevance_without_props", 0.6))

        cand_props = self.get_transcreation_properties(candidate_label, culture_name=target_culture)
        if not source_properties and not cand_props:
            return {
                "category_match": neutral,
                "context_match": neutral,
                "format_match": neutral,
                "visual_similarity": neutral,
                "cultural_relevance": rel_with_props,
            }

        def _overlap_score(left: Any, right: Any) -> float:
            left_set = {
                self._normalize_property_token(str(x))
                for x in (left if isinstance(left, list) else [left])
                if str(x).strip()
            }
            right_set = {
                self._normalize_property_token(str(x))
                for x in (right if isinstance(right, list) else [right])
                if str(x).strip()
            }
            left_set.discard("")
            right_set.discard("")
            if not left_set or not right_set:
                return empty_overlap
            return len(left_set.intersection(right_set)) / max(len(left_set.union(right_set)), 1)

        scene_tokens = self._normalize_tokens(scene_context)
        source_contexts = source_properties.get("contexts") or []
        cand_contexts = cand_props.get("contexts") or []
        context_score = _overlap_score(source_contexts, cand_contexts)
        for ctx in cand_contexts:
            ctx_norm = str(ctx).replace("_", " ")
            if ctx_norm in (scene_context or "").lower():
                context_score = max(context_score, scene_boost)
            if self._normalize_property_token(str(ctx)) in scene_tokens:
                context_score = max(context_score, token_boost)

        return {
            "category_match": _overlap_score(
                source_properties.get("category"),
                cand_props.get("category"),
            ),
            "context_match": context_score,
            "format_match": _overlap_score(
                source_properties.get("format"),
                cand_props.get("format"),
            ),
            "visual_similarity": _overlap_score(
                source_properties.get("visual_features"),
                cand_props.get("visual_features"),
            ),
            "cultural_relevance": rel_with_props if cand_props else rel_without_props,
        }

    def rank_candidates_hybrid(
        self,
        query: str,
        candidates: List[str],
        source_properties: Dict[str, Any],
        target_culture: str,
        scene_context: str = "",
        log_context: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        if not candidates:
            return candidates
        from src.reasoning.policy_config import get_hybrid_logging_config, get_policy_bool, get_policy_float_dict

        log_cfg = get_hybrid_logging_config()
        log_detail = bool(log_cfg.get("log_detail"))
        log_top_n = max(1, int(log_cfg.get("log_top_n", 5)))
        query_max_chars = max(20, int(log_cfg.get("log_query_max_chars", 120)))

        try:
            hybrid_enabled = get_policy_bool("hybrid_candidate_ranking.enabled")
            weights = get_policy_float_dict("hybrid_candidate_ranking.weights")
        except KeyError:
            hybrid_enabled = True
            raw = self._graph_knowledge.get("hybrid_ranking_weights")
            weights = (
                {str(k): float(v) for k, v in raw.items()}
                if isinstance(raw, dict) and raw
                else {}
            )
        if not weights:
            raw = self._graph_knowledge.get("hybrid_ranking_weights")
            weights = (
                {str(k): float(v) for k, v in raw.items()}
                if isinstance(raw, dict) and raw
                else {}
            )

        ctx = log_context or {}
        obj_label = str(ctx.get("label") or "").strip()
        obj_type = str(ctx.get("type") or "").strip()
        query_preview = (query or "").strip()
        if len(query_preview) > query_max_chars:
            query_preview = query_preview[: query_max_chars - 3] + "..."

        embedding_query = query
        query_views: Optional[Dict[str, str]] = None
        if source_properties and obj_label:
            query_views = self.build_query_embedding_views(
                obj_label, source_properties, scene_context=scene_context
            )
            rich_query = self.build_query_embedding_text(
                obj_label, source_properties, scene_context=scene_context
            )
            if rich_query:
                embedding_query = rich_query

        if not hybrid_enabled:
            embedding_only = self.rank_candidates_by_embedding(
                embedding_query, candidates, query_views=query_views
            )
            if log_detail:
                logger.info(
                    "Hybrid KG rank: label=%s type=%s target=%s mode=embedding_only "
                    "pool=%d query=%r top=%s",
                    obj_label or "-",
                    obj_type or "-",
                    target_culture,
                    len(candidates),
                    query_preview,
                    embedding_only[:log_top_n],
                )
            return embedding_only

        embedding_ranked = self.rank_candidates_by_embedding(
            embedding_query, candidates, query_views=query_views
        )
        embedding_rank_score = {
            label: 1.0 - (idx / max(len(embedding_ranked), 1))
            for idx, label in enumerate(embedding_ranked)
        }
        scored: List[Tuple[float, str, Dict[str, float]]] = []
        for label in candidates:
            prop_scores = self.score_candidate_properties(
                source_properties,
                label,
                target_culture,
                scene_context=scene_context,
            )
            total = 0.0
            weight_sum = 0.0
            for key, weight in weights.items():
                if key == "embedding_similarity":
                    component = embedding_rank_score.get(label, 0.0)
                else:
                    component = float(prop_scores.get(key, 0.0))
                total += weight * component
                weight_sum += weight
            final_score = total / weight_sum if weight_sum else 0.0
            scored.append((final_score, label, prop_scores))
        scored.sort(key=lambda item: item[0], reverse=True)
        ranked = [label for _, label, _ in scored]

        if log_detail:
            weight_summary = ",".join(f"{k}={v:.2f}" for k, v in sorted(weights.items()))
            hybrid_top = [
                _format_hybrid_candidate_score(label, score, prop_scores, embedding_rank_score, weights)
                for score, label, prop_scores in scored[:log_top_n]
            ]
            logger.info(
                "Hybrid KG rank: label=%s type=%s target=%s mode=hybrid pool=%d "
                "query=%r source_props=%s weights={%s}",
                obj_label or "-",
                obj_type or "-",
                target_culture,
                len(candidates),
                query_preview,
                _summarize_properties_for_log(source_properties),
                weight_summary,
            )
            logger.info(
                "Hybrid KG rank detail: label=%s embedding_top=%s hybrid_top=%s",
                obj_label or "-",
                embedding_ranked[:log_top_n],
                hybrid_top,
            )
        return ranked

    def _load_graph_data(self, data: dict) -> None:
        # 1. Load Nodes
        if "nodes" in data:
            for n in data["nodes"]:
                self.nodes[n["id"]] = n

        # 2. Load Edges and Build Indexes
        edges = data.get("edges") or data.get("links") or []
        country_nodes = {nid: n["label"] for nid, n in self.nodes.items() if n.get("type") == "COUNTRY"}
        self._part_of = {}
        self._scope_children = {}
        for edge in edges:
            if (edge.get("relation") or "") == self._rel_part_of:
                child, parent = edge.get("source"), edge.get("target")
                if child and parent:
                    self._part_of[child] = parent
                    self._scope_children.setdefault(parent, [])
                    if child not in self._scope_children[parent]:
                        self._scope_children[parent].append(child)

        def country_label_for_scope(scope_id: str) -> Optional[str]:
            node = self.nodes.get(scope_id)
            if not node:
                return None
            if node.get("type") == "COUNTRY":
                return str(node.get("label") or "")
            if node.get("type") == "CULTURE":
                embedded = node.get("country_label")
                if embedded:
                    return str(embedded)
            cur, seen = scope_id, set()
            while cur and cur not in seen:
                seen.add(cur)
                n = self.nodes.get(cur)
                if not n:
                    break
                if n.get("type") == "COUNTRY":
                    return str(n.get("label") or "")
                if n.get("type") == "CULTURE" and n.get("country_label"):
                    return str(n.get("country_label"))
                cur = self._part_of.get(cur)
            return None

        for edge in edges:
            if (edge.get("relation") or "") == self._rel_part_of:
                continue
            source = edge.get("source")
            target = edge.get("target")
            if not source or not target:
                continue
            if source not in self.nodes:
                continue
            source_node = self.nodes[source]
            src_type = source_node.get("type")
            if src_type == "COUNTRY":
                country_label = country_nodes.get(source)
            elif src_type == "CULTURE":
                country_label = country_label_for_scope(source)
            else:
                continue
            if not country_label:
                continue
            target_node = self.nodes.get(target)
            if not target_node:
                continue
            t_type = target_node.get("type", "UNKNOWN")
            if t_type in {"COUNTRY", "CULTURE"}:
                continue
            self._node_to_country[target] = country_label
            if country_label not in self._country_type_index:
                self._country_type_index[country_label] = {}
            if t_type not in self._country_type_index[country_label]:
                self._country_type_index[country_label][t_type] = []
            bucket = self._country_type_index[country_label][t_type]
            tid = target_node.get("id")
            if not any(str(x.get("id")) == str(tid) for x in bucket):
                bucket.append(target_node)
            if source not in self._scope_type_index:
                self._scope_type_index[source] = {}
            if t_type not in self._scope_type_index[source]:
                self._scope_type_index[source][t_type] = []
            scope_bucket = self._scope_type_index[source][t_type]
            if not any(str(x.get("id")) == str(tid) for x in scope_bucket):
                scope_bucket.append(target_node)
            if t_type != "COUNTRY":
                self._cultural_types.add(t_type)

        # Mappings may be embedded in the graph file (same as countries_graph.json schema)
        if data.get("label_aliases"):
            raw_aliases = data.get("label_aliases") or {}
            if isinstance(raw_aliases, dict):
                self._label_aliases.update(
                    {
                        str(k).strip(): str(v).strip()
                        for k, v in raw_aliases.items()
                        if str(k).strip() and str(v).strip()
                    }
                )
        if data.get("label_to_type"):
            self._label_to_type = {k.lower(): v for k, v in data["label_to_type"].items()}
        if data.get("preferred_substitutions"):
            self._preferred_substitutions = data["preferred_substitutions"]
        if data.get("approved_mappings"):
            self._approved_mappings = list(data.get("approved_mappings") or [])
        if data.get("source_property_inference"):
            raw_source_props = data.get("source_property_inference") or {}
            if isinstance(raw_source_props, dict):
                self._source_property_inference = {
                    str(k).strip().lower(): dict(v)
                    for k, v in raw_source_props.items()
                    if isinstance(v, dict) and str(k).strip()
                }
        self._merge_legacy_preferred_into_approved()

        knowledge_block = data.get("knowledge") or {}
        if isinstance(knowledge_block, dict):
            self._graph_knowledge = knowledge_block
        raw_compound = data.get("compound_label_resolution") or knowledge_block.get(
            "compound_label_resolution"
        )
        if isinstance(raw_compound, dict) and raw_compound:
            self._compound_label_config = raw_compound
        raw_apparel_mappings = data.get("cross_culture_apparel_mappings") or knowledge_block.get(
            "cross_culture_apparel_mappings"
        )
        if isinstance(raw_apparel_mappings, list):
            self._cross_culture_apparel_mappings = [
                dict(entry) for entry in raw_apparel_mappings if isinstance(entry, dict)
            ]
        raw_cross = data.get("cross_culture_clothing") or knowledge_block.get(
            "cross_culture_clothing"
        )
        if isinstance(raw_cross, dict) and raw_cross:
            self._cross_culture_clothing = raw_cross
            if not self._cross_culture_apparel_mappings:
                self._cross_culture_apparel_mappings = [raw_cross]
        raw_reasoning = (
            data.get("reasoning_knowledge")
            or knowledge_block.get("reasoning_knowledge")
            or {}
        )
        if isinstance(raw_reasoning, dict) and raw_reasoning:
            self._reasoning_knowledge = raw_reasoning

        embedding_meta = data.get("embeddings") or {}
        if isinstance(embedding_meta, dict):
            self._graph_embeddings_meta = embedding_meta
            model_name = str(embedding_meta.get("model") or "").strip()
            if model_name:
                self._graph_embedding_model = model_name
        for node in self.nodes.values():
            label = str(node.get("label") or "").strip()
            if not label:
                continue
            key = label.lower()
            emb_text = str(node.get("embedding_text") or "").strip()
            if emb_text:
                self._label_embedding_text[key] = emb_text
            vector = node.get("embedding")
            if isinstance(vector, list) and vector:
                self._label_graph_embeddings[key] = [float(x) for x in vector]
            raw_views = node.get("embedding_views")
            if isinstance(raw_views, dict) and raw_views:
                self._label_graph_embedding_views[key] = {
                    str(view): [float(x) for x in vec]
                    for view, vec in raw_views.items()
                    if isinstance(vec, list) and vec
                }
            raw_views_text = node.get("embedding_views_text")
            if isinstance(raw_views_text, dict) and raw_views_text:
                self._label_embedding_views_text[key] = {
                    str(k): str(v) for k, v in raw_views_text.items() if str(v).strip()
                }

        logger.info(
            "Loaded Knowledge Graph: %d nodes, %d edges, %d embeddings (%d multi-view).",
            len(self.nodes),
            len(edges),
            len(self._label_graph_embeddings),
            len(self._label_graph_embedding_views),
        )

    def find_node(self, label: str) -> Optional[CulturalNode]:
        """Find a node by label (case-insensitive), resolving label_aliases first."""
        label_lower = self.resolve_label_alias(label).lower()
        for node in self.nodes.values():
            if node.get("label", "").lower() == label_lower:
                return CulturalNode(**node)
        return None

    def get_culture_of_node(self, node_id: str) -> Optional[str]:
        """
        Finds the country/culture associated with a node using pre-built index.
        """
        return self._node_to_country.get(node_id)

    def get_nodes_by_type_and_culture(self, node_type: str, culture_name: str) -> List[CulturalNode]:
        """
        Returns all nodes of a specific type associated with a specific culture using pre-built index.
        """
        culture_key = None
        for k in self._country_type_index.keys():
            if k.lower() == culture_name.lower():
                culture_key = k
                break
        if not culture_key:
            return []
        nodes = self._country_type_index[culture_key].get(node_type, [])
        return [CulturalNode(**n) for n in nodes]

    def get_candidates_by_scope_traversal(self, node_type: str, culture_name: str) -> List[CulturalNode]:
        """
        Traverse COUNTRY/CULTURE scope hierarchy and collect typed concept nodes.
        Returns nearest-scope-first candidates with de-duplication by node id.
        """
        if not node_type or not culture_name:
            return []
        country_node_ids = [
            node_id
            for node_id, node in self.nodes.items()
            if str(node.get("type") or "") == "COUNTRY"
            and str(node.get("label") or "").lower() == culture_name.lower()
        ]
        if not country_node_ids:
            return []
        target_type = str(node_type or "").upper()
        ordered_scope_ids: List[str] = []
        visited: Set[str] = set()
        queue: List[str] = list(country_node_ids)
        while queue:
            scope_id = queue.pop(0)
            if scope_id in visited:
                continue
            visited.add(scope_id)
            ordered_scope_ids.append(scope_id)
            for child in self._scope_children.get(scope_id, []):
                child_node = self.nodes.get(child) or {}
                child_type = str(child_node.get("type") or "")
                if child_type == "CULTURE" and child not in visited:
                    queue.append(child)

        candidate_nodes: List[CulturalNode] = []
        seen_node_ids: Set[str] = set()
        for scope_id in ordered_scope_ids:
            typed_nodes = (self._scope_type_index.get(scope_id) or {}).get(target_type, [])
            for node in typed_nodes:
                node_id = str(node.get("id") or "")
                if not node_id or node_id in seen_node_ids:
                    continue
                seen_node_ids.add(node_id)
                candidate_nodes.append(CulturalNode(**node))
        return candidate_nodes

    # --- Cultural KB API (for K(c) format) ---

    def _culture_key(self, culture_name: str) -> Optional[str]:
        for k in self._cultural_kb.keys():
            if k.lower() == culture_name.lower():
                return k
        return None

    def get_kb_entry(self, culture_name: str) -> Optional[CulturalKBEntry]:
        """Return the full KB entry for a target culture, if using KB format."""
        key = self._culture_key(culture_name)
        return self._cultural_kb.get(key) if key else None

    def get_candidates_from_kb(self, culture_name: str, object_label: str, obj_type: str) -> List[str]:
        """
        Retrieve candidate substitutes from the KB for a given object and type.
        Returns list of target labels (empty if KB format not used or no match).
        """
        entry = self.get_kb_entry(culture_name)
        if not entry:
            return []
        subs = entry.substitutions.get(obj_type, [])
        label_lower = object_label.lower()
        for se in subs:
            if se.source.lower() == label_lower:
                return list(se.targets)
        return []

    def get_avoid_list(self, culture_name: str) -> List[str]:
        """Negative constraints (avoid list) for the target culture."""
        entry = self.get_kb_entry(culture_name)
        avoid = list(entry.avoid) if entry else []
        for culture_key, items in self._culture_avoid.items():
            if culture_key.lower() == (culture_name or "").lower():
                for item in items:
                    if item and item not in avoid:
                        avoid.append(item)
                break
        return avoid

    def get_style_priors(self, culture_name: str) -> Optional[StylePriors]:
        """Stylistic priors (palette, motifs) for the target culture."""
        entry = self.get_kb_entry(culture_name)
        return entry.style_priors if entry else None

    def get_sensitivity_notes(self, culture_name: str) -> List[str]:
        """Sensitivity notes that discourage harmful or cliched edits."""
        entry = self.get_kb_entry(culture_name)
        return list(entry.sensitivity_notes) if entry else []

    def resolve_label_alias(self, label: str) -> str:
        """Map pipeline labels (e.g. India Flag) to canonical KG node labels (Indian Flag)."""
        text = str(label or "").strip()
        if not text:
            return text
        return self._label_aliases.get(text) or self._label_aliases.get(text.lower()) or text

    def get_item_by_label(self, label: str, culture_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        key = self.resolve_label_alias(label).strip().lower()
        if not key:
            return None
        for node in self.nodes.values():
            node_label = str(node.get("label") or "").strip().lower()
            if node_label != key:
                continue
            node_culture = self._node_to_country.get(str(node.get("id")))
            if culture_name and node_culture and node_culture.lower() != culture_name.lower():
                continue
            return dict(node)
        return None

    def get_visual_attributes(self, label: str, obj_type: str, culture_name: str = "") -> Dict[str, str]:
        canonical = self.resolve_label_alias(label)
        mapping_attrs = self._visual_attributes_by_label.get(str(canonical or "").strip())
        if not mapping_attrs:
            mapping_attrs = self._visual_attributes_by_label.get(str(label or "").strip())
        if isinstance(mapping_attrs, dict) and all(
            str(mapping_attrs.get(key) or "").strip()
            for key in ("shape", "color", "texture", "context")
        ):
            return {
                "shape": str(mapping_attrs.get("shape") or "").strip(),
                "color": str(mapping_attrs.get("color") or "").strip(),
                "texture": str(mapping_attrs.get("texture") or "").strip(),
                "context": str(mapping_attrs.get("context") or "").strip(),
            }
        item = self.get_item_by_label(label, culture_name=culture_name) or {}
        existing = item.get("visual_attributes")
        if isinstance(existing, dict):
            attrs = {
                "shape": str(existing.get("shape") or "").strip(),
                "color": str(existing.get("color") or "").strip(),
                "texture": str(existing.get("texture") or "").strip(),
                "context": str(existing.get("context") or "").strip(),
            }
            if all(attrs.values()):
                return attrs
        return self._infer_visual_attributes(label, obj_type, culture_name)

    def _infer_visual_attributes(self, label: str, obj_type: str, culture_name: str = "") -> Dict[str, str]:
        cfg = self._visual_inference or {}
        defaults = cfg.get("defaults") if isinstance(cfg.get("defaults"), dict) else {}
        text = re.sub(r"[^a-z0-9 ]+", " ", (label or "").lower()).strip()
        tokens = [t for t in text.split() if t]
        base_color = str(defaults.get("base_color") or "multicolor")
        for group in cfg.get("color_by_token_groups") or []:
            if not isinstance(group, dict):
                continue
            group_tokens = [str(t).lower() for t in (group.get("tokens") or []) if str(t).strip()]
            if group_tokens and any(t in text for t in group_tokens):
                base_color = str(group.get("color") or base_color)
                break
        shape = str(defaults.get("shape") or "recognizable local form")
        for group in cfg.get("shape_by_token_groups") or []:
            if not isinstance(group, dict):
                continue
            group_tokens = [str(t).lower() for t in (group.get("tokens") or []) if str(t).strip()]
            if group_tokens and any(t in text for t in group_tokens):
                shape = str(group.get("shape") or shape)
                break
        texture = str(defaults.get("texture") or "natural material texture")
        texture_by_type = cfg.get("texture_by_type") if isinstance(cfg.get("texture_by_type"), dict) else {}
        obj_upper = (obj_type or "").upper()
        if obj_upper in texture_by_type:
            texture = str(texture_by_type[obj_upper])
        elif obj_upper == "FOOD":
            texture = str(defaults.get("texture_food") or texture)
        elif obj_upper in {"CLOTHING", "ART"}:
            texture = str(defaults.get("texture_clothing_art") or texture)
        context = str(defaults.get("context") or "placed naturally in the scene")
        culture_template = str(cfg.get("context_with_culture_template") or "").strip()
        if culture_name and culture_template:
            context = culture_template.format(culture_name=culture_name)
        feature_template = str(cfg.get("context_feature_template") or "").strip()
        if tokens and feature_template:
            context = feature_template.format(context=context, token=tokens[0])
        return {
            "shape": shape,
            "color": base_color,
            "texture": texture,
            "context": context,
        }

    def get_scene_candidates(self, culture_name: str) -> List[Dict[str, Any]]:
        cfg = self._scene_inference or {}
        candidate_types = {
            str(t).strip().upper()
            for t in (cfg.get("candidate_node_types") or ["SCENE", "PLACE", "EVENT", "ARCHITECTURE"])
            if str(t).strip()
        }
        default_lighting = str(cfg.get("default_lighting") or "natural")
        default_style = str(cfg.get("default_style") or "vibrant")
        element_template = str(cfg.get("element_detail_template") or "{name} details")
        local_context_template = str(cfg.get("local_context_template") or "{culture_name} local context")
        scenes: List[Dict[str, Any]] = []
        for node in self.nodes.values():
            node_type = str(node.get("type") or "").upper()
            if node_type not in candidate_types:
                continue
            node_id = str(node.get("id") or "")
            country = self._node_to_country.get(node_id, "")
            if culture_name and country and country.lower() != culture_name.lower():
                continue
            name = str(node.get("label") or "").strip()
            if not name:
                continue
            local_context = local_context_template.format(culture_name=culture_name).strip()
            scenes.append(
                {
                    "name": name,
                    "tags": [node_type.lower(), culture_name.lower() if culture_name else "culture"],
                    "elements": [element_template.format(name=name), local_context],
                    "lighting": default_lighting,
                    "style": default_style,
                }
            )
        if scenes:
            return scenes
        fallback_cfg = cfg.get("fallback_scene") if isinstance(cfg.get("fallback_scene"), dict) else {}
        if culture_name:
            name_template = str(fallback_cfg.get("name_template") or "{culture_name} street market")
            fallback_name = name_template.format(culture_name=culture_name).strip()
        else:
            fallback_name = str(fallback_cfg.get("name_without_culture") or "local street market")
        return [
            {
                "name": fallback_name,
                "tags": list(fallback_cfg.get("tags") or ["food", "crowded", "local"]),
                "elements": list(fallback_cfg.get("elements") or ["vendors", "signboards", "people"]),
                "lighting": default_lighting,
                "style": default_style,
            }
        ]

    def _resolve_embedding_model_name(self) -> str:
        if self._graph_embedding_model:
            return self._graph_embedding_model
        scene_model = str((self._scene_inference or {}).get("embedding_model") or "").strip()
        if scene_model:
            return scene_model
        from src.reasoning.kg_settings import default_embedding_model

        return default_embedding_model(
            graph_embeddings=self._graph_embeddings_meta,
            graph_knowledge=self._graph_knowledge,
        )

    def _get_runtime_embedding_model(self):
        from sentence_transformers import SentenceTransformer

        if self._embedding_components is None:
            model_name = self._resolve_embedding_model_name()
            self._embedding_components = {
                "model": SentenceTransformer(model_name),
                "label_embeddings": {},
                "label_view_embeddings": {},
                "text_embeddings": {},
            }
        return self._embedding_components

    def _embedding_view_weights(self) -> Dict[str, float]:
        from src.reasoning.kg_settings import embedding_view_weights

        weights = embedding_view_weights(
            graph_embeddings=self._graph_embeddings_meta,
            profiles_data=self._embedding_profiles,
            graph_knowledge=self._graph_knowledge,
        )
        if weights:
            return weights
        scene_weights = (self._scene_inference or {}).get("embedding_view_weights")
        if isinstance(scene_weights, dict) and scene_weights:
            total = sum(float(v) for v in scene_weights.values())
            if total > 0:
                return {str(k): float(v) / total for k, v in scene_weights.items()}
        return {}

    def _encode_text_vector(self, text: str, model) -> Optional[Any]:
        import numpy as np

        if not text or model is None:
            return None
        comp = self._embedding_components
        if not comp:
            return None
        text_embs = comp.setdefault("text_embeddings", {})
        if text in text_embs:
            return text_embs[text]
        vec = model.encode([text])[0]
        text_embs[text] = vec
        return np.array(vec, dtype=float)

    def _embedding_views_for_label(self, label: str, model) -> Dict[str, Any]:
        import numpy as np

        key = str(label or "").strip().lower()
        if not key:
            return {}
        graph_views = self._label_graph_embedding_views.get(key)
        if graph_views:
            return {view: np.array(vec, dtype=float) for view, vec in graph_views.items()}
        comp = self._embedding_components
        if not comp:
            return {}
        label_view_embs = comp.setdefault("label_view_embeddings", {})
        if label in label_view_embs:
            return label_view_embs[label]
        views_text = self.get_embedding_views_text(label)
        encoded: Dict[str, Any] = {}
        for view_name, text in views_text.items():
            vec = self._encode_text_vector(str(text), model)
            if vec is not None:
                encoded[view_name] = vec
        if encoded:
            label_view_embs[label] = encoded
        return encoded

    def _embedding_vector_for_label(self, label: str, model) -> Optional[Any]:
        import numpy as np

        view_vectors = self._embedding_views_for_label(label, model)
        if view_vectors:
            return np.mean(np.stack(list(view_vectors.values())), axis=0)
        key = str(label or "").strip().lower()
        if not key:
            return None
        graph_vec = self._label_graph_embeddings.get(key)
        if graph_vec:
            return np.array(graph_vec, dtype=float)
        comp = self._embedding_components
        if not comp:
            return None
        label_embs = comp.setdefault("label_embeddings", {})
        if label in label_embs:
            return label_embs[label]
        emb_text = self.get_embedding_text(label)
        return self._encode_text_vector(emb_text or label, model)

    def _fused_embedding_similarity(
        self,
        query_views: Dict[str, Any],
        candidate_views: Dict[str, Any],
    ) -> float:
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        if not query_views or not candidate_views:
            return 0.0
        weights = self._embedding_view_weights()
        score = 0.0
        weight_sum = 0.0
        for view_name, weight in weights.items():
            q_vec = query_views.get(view_name)
            c_vec = candidate_views.get(view_name)
            if q_vec is None or c_vec is None:
                continue
            sim = float(cosine_similarity(np.array([q_vec]), np.array([c_vec]))[0][0])
            score += weight * sim
            weight_sum += weight
        if weight_sum <= 0:
            pairs = []
            for q_view in query_views.values():
                for c_view in candidate_views.values():
                    pairs.append(
                        float(cosine_similarity(np.array([q_view]), np.array([c_view]))[0][0])
                    )
            return max(pairs) if pairs else 0.0
        return score / weight_sum

    def warmup_embeddings(self, all_labels: List[str]) -> None:
        """
        Pre-cache label vectors from the graph sidecar.

        Does not load SentenceTransformer unless some labels are missing from the
        precomputed sidecar (see embedding_lazy_model_load policy).
        """
        if not all_labels:
            return
        import numpy as np

        start = time.monotonic()
        if self._embedding_components is None:
            self._embedding_components = {
                "model": None,
                "label_embeddings": {},
                "label_view_embeddings": {},
                "text_embeddings": {},
            }
        label_embs = self._embedding_components.setdefault("label_embeddings", {})
        missing_labels: List[str] = []
        from_graph = 0
        for lb in all_labels:
            if lb in label_embs:
                continue
            key = str(lb).strip().lower()
            graph_vec = self._label_graph_embeddings.get(key)
            if graph_vec is not None:
                label_embs[lb] = np.asarray(graph_vec, dtype=float)
                from_graph += 1
                continue
            missing_labels.append(lb)

        lazy_model = True
        try:
            from src.reasoning.policy_config import get_policy_bool

            lazy_model = get_policy_bool("embedding_lazy_model_load")
        except KeyError:
            pass

        encoded_runtime = 0
        if missing_labels and not lazy_model:
            try:
                comp = self._get_runtime_embedding_model()
                model = comp["model"]
                for lb in missing_labels:
                    vec = self._embedding_vector_for_label(lb, model)
                    if vec is not None:
                        label_embs[lb] = vec
                        encoded_runtime += 1
            except Exception as exc:
                logger.warning("Embedding warmup (runtime encode) failed: %s", exc)
        elif missing_labels and lazy_model:
            logger.info(
                "Embedding warmup skipped runtime encode for %d labels not in sidecar "
                "(lazy model load; encode on first ranking call).",
                len(missing_labels),
            )

        logger.info(
            "Embedding warmup complete in %.2fs: %d cached (%d from sidecar, %d runtime-encoded, "
            "%d sidecar labels available)",
            time.monotonic() - start,
            len(label_embs),
            from_graph,
            encoded_runtime,
            len(self._label_graph_embeddings),
        )

    def rank_candidates_by_embedding(
        self,
        query: str,
        candidates: List[str],
        query_views: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        if not query or not candidates:
            return candidates
        try:
            import numpy as np
        except Exception:
            return candidates
        try:
            try:
                comp = self._get_runtime_embedding_model()
                model = comp["model"]
            except Exception:
                return candidates

            if query_views:
                encoded_query_views: Dict[str, Any] = {}
                for view_name, text in query_views.items():
                    vec = self._encode_text_vector(str(text), model)
                    if vec is not None:
                        encoded_query_views[view_name] = vec
            else:
                q_vec = self._encode_text_vector(query, model)
                if q_vec is None:
                    return candidates
                encoded_query_views = {"semantic": q_vec}

            pairs: List[Tuple[float, str]] = []
            for candidate in candidates:
                cand_views = self._embedding_views_for_label(candidate, model)
                if cand_views:
                    sim = self._fused_embedding_similarity(encoded_query_views, cand_views)
                else:
                    c_vec = self._embedding_vector_for_label(candidate, model)
                    if c_vec is None:
                        continue
                    q_mean = np.mean(np.stack(list(encoded_query_views.values())), axis=0)
                    from sklearn.metrics.pairwise import cosine_similarity

                    sim = float(cosine_similarity(np.array([q_mean]), np.array([c_vec]))[0][0])
                pairs.append((sim, candidate))

            if not pairs:
                return candidates
            pairs.sort(key=lambda item: item[0], reverse=True)
            ranked = [label for _, label in pairs]
            remaining = [c for c in candidates if c not in ranked]
            return ranked + remaining
        except Exception:
            return candidates
