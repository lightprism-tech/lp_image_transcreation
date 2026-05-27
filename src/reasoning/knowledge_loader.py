import json
import logging
import os
import re
from typing import List, Dict, Optional, Union, Set, Any, Tuple
from src.reasoning.schemas import CulturalNode, CulturalKBEntry, StylePriors, SubstitutionEntry

logger = logging.getLogger(__name__)

_DEFAULT_MAPPINGS_FILENAME = "cultural_mappings.json"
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
        self._cultural_kb: Dict[str, CulturalKBEntry] = {}
        self._is_kb_format = False
        self._label_to_type: Dict[str, str] = {}
        self._preferred_substitutions: List[Dict[str, str]] = []
        self._substitution_rules: List[Dict[str, Any]] = []
        self._visual_attributes_by_label: Dict[str, Dict[str, str]] = {}
        self._culture_avoid: Dict[str, List[str]] = {}
        self._cultural_types: Set[str] = set()
        self._embedding_components = None
        self._part_of: Dict[str, str] = {}
        self._visual_inference: Dict[str, Any] = {}
        self._scene_inference: Dict[str, Any] = {}
        self._mappings_filename = _DEFAULT_MAPPINGS_FILENAME
        self._rel_part_of = _DEFAULT_REL_PART_OF

        self._load(graph_path)
        self._load_cultural_mappings(graph_path)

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
            self._substitution_rules = data.get("substitution_rules") or []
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
            logger.info(
                "Loaded cultural mappings from file: %d label_to_type, %d preferred_substitutions, "
                "%d substitution_rules, %d visual overrides.",
                len(self._label_to_type),
                len(self._preferred_substitutions),
                len(self._substitution_rules),
                len(self._visual_attributes_by_label),
            )
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not load cultural mappings from %s: %s", mappings_path, e)

    def get_cultural_types(self) -> Set[str]:
        """Return set of types in the KG that are culture-related (have per-country attributes). Excludes COUNTRY."""
        return set(self._cultural_types)

    def get_label_to_type(self) -> Dict[str, str]:
        """Return label -> cultural type mapping from KB (e.g. bicycle -> SPORT)."""
        return dict(self._label_to_type)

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

    def get_preferred_substitution(self, object_label: str, target_culture: str) -> Optional[str]:
        """Return preferred target_object for (object_label, target_culture) from KB, or None."""
        obj_lower = (object_label or "").lower()
        culture_lower = (target_culture or "").lower()
        for entry in self._preferred_substitutions:
            if (entry.get("object_label") or "").lower() == obj_lower and (
                entry.get("target_culture") or ""
            ).lower() == culture_lower:
                return entry.get("target_object")
        return None

    def _load_graph_data(self, data: dict) -> None:
        # 1. Load Nodes
        if "nodes" in data:
            for n in data["nodes"]:
                self.nodes[n["id"]] = n

        # 2. Load Edges and Build Indexes
        edges = data.get("edges") or data.get("links") or []
        country_nodes = {nid: n["label"] for nid, n in self.nodes.items() if n.get("type") == "COUNTRY"}
        self._part_of = {}
        for edge in edges:
            if (edge.get("relation") or "") == self._rel_part_of:
                child, parent = edge.get("source"), edge.get("target")
                if child and parent:
                    self._part_of[child] = parent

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
            if t_type != "COUNTRY":
                self._cultural_types.add(t_type)

        # Mappings may be embedded in the graph file (same as countries_graph.json schema)
        if data.get("label_to_type"):
            self._label_to_type = {k.lower(): v for k, v in data["label_to_type"].items()}
        if data.get("preferred_substitutions"):
            self._preferred_substitutions = data["preferred_substitutions"]

        logger.info("Loaded Knowledge Graph: %d nodes, %d edges.", len(self.nodes), len(edges))

    def find_node(self, label: str) -> Optional[CulturalNode]:
        """Find a node by label (case-insensitive)."""
        label_lower = label.lower()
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

    def get_item_by_label(self, label: str, culture_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        key = (label or "").strip().lower()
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

    def warmup_embeddings(self, all_labels: List[str]) -> None:
        """Pre-load the embedding model and encode all KB labels once."""
        if not all_labels:
            return
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
        except Exception:
            return
        try:
            if self._embedding_components is None:
                model_name = str(
                    (self._scene_inference or {}).get("embedding_model") or "all-MiniLM-L6-v2"
                ).strip()
                self._embedding_components = {
                    "model": SentenceTransformer(model_name),
                    "label_embeddings": {},
                }
            comp = self._embedding_components
            label_embs = comp.get("label_embeddings", {})
            new_labels = [lb for lb in all_labels if lb not in label_embs]
            if new_labels:
                vecs = comp["model"].encode(new_labels)
                for lb, vec in zip(new_labels, vecs):
                    label_embs[lb] = vec
                comp["label_embeddings"] = label_embs
            logger.info("Embedding warmup complete: %d labels cached", len(label_embs))
        except Exception as exc:
            logger.warning("Embedding warmup failed: %s", exc)

    def rank_candidates_by_embedding(self, query: str, candidates: List[str]) -> List[str]:
        if not query or not candidates:
            return candidates
        try:
            from sentence_transformers import SentenceTransformer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np
        except Exception:
            return candidates
        try:
            if self._embedding_components is None:
                model_name = str(
                    (self._scene_inference or {}).get("embedding_model") or "all-MiniLM-L6-v2"
                ).strip()
                self._embedding_components = {
                    "model": SentenceTransformer(model_name),
                    "label_embeddings": {},
                }
            comp = self._embedding_components
            model = comp["model"]
            label_embs = comp.get("label_embeddings", {})
            uncached = [c for c in candidates if c not in label_embs]
            if uncached:
                vecs = model.encode(uncached)
                for lb, vec in zip(uncached, vecs):
                    label_embs[lb] = vec
                comp["label_embeddings"] = label_embs
            q_emb = model.encode([query])
            c_emb = np.array([label_embs[c] for c in candidates])
            sims = cosine_similarity(q_emb, c_emb)[0]
            pairs: List[Tuple[float, str]] = list(zip(sims.tolist(), candidates))
            pairs.sort(key=lambda x: x[0], reverse=True)
            return [p[1] for p in pairs]
        except Exception:
            return candidates
