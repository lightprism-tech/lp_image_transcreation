import json
import logging
import os
import shutil
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logger = logging.getLogger(__name__)

def _kg_build_config() -> Dict[str, Any]:
    from src.reasoning.kg_settings import load_kg_config_file

    return load_kg_config_file()


def _kg_knowledge_block(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg if cfg is not None else _kg_build_config()
    block = cfg.get("knowledge") or {}
    return dict(block) if isinstance(block, dict) else {}


def _kg_embeddings_block(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg if cfg is not None else _kg_build_config()
    block = cfg.get("embeddings") or {}
    return dict(block) if isinstance(block, dict) else {}


def _kg_topology_block(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg if cfg is not None else _kg_build_config()
    block = cfg.get("topology") or {}
    return dict(block) if isinstance(block, dict) else {}


def _embedding_schema_version(cfg: Optional[Dict[str, Any]] = None) -> str:
    return str(_kg_embeddings_block(cfg).get("schema") or "node_embedding_v2_multiview")


def _embedding_view_names(cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    from src.reasoning.kg_settings import embedding_view_names

    names = embedding_view_names()
    if names:
        return names
    views = _kg_embeddings_block(cfg).get("views")
    if isinstance(views, list) and views:
        return [str(v) for v in views]
    return []


def _scope_excluded_types(cfg: Optional[Dict[str, Any]] = None) -> Set[str]:
    raw = _kg_knowledge_block(cfg).get("scope_excluded_node_types")
    if isinstance(raw, list) and raw:
        return {str(t).strip().upper() for t in raw if str(t).strip()}
    return {"COUNTRY", "CULTURE"}


def _rel_associated_with(cfg: Optional[Dict[str, Any]] = None) -> str:
    return str(
        _kg_knowledge_block(cfg).get("relation_associated_with") or "ASSOCIATED_WITH"
    )


def _rel_part_of(cfg: Optional[Dict[str, Any]] = None) -> str:
    return str(_kg_knowledge_block(cfg).get("relation_part_of") or "PART_OF")


def _max_attr_edges_per_culture(cfg: Optional[Dict[str, Any]] = None) -> int:
    env_val = str(os.environ.get("KG_MAX_ATTRS_PER_CULTURE") or "").strip()
    if env_val:
        return int(env_val)
    return int(_kg_knowledge_block(cfg).get("max_attr_edges_per_culture") or 75)


def _patch_multiprocess_resource_tracker() -> None:
    """
    Python 3.12 removed RLock._recursion_count; multiprocess resource_tracker teardown
    can raise AttributeError on Windows during interpreter exit. Patch to no-op safely.
    """
    if sys.platform != "win32" or sys.version_info < (3, 12):
        return
    try:
        import multiprocess.resource_tracker as resource_tracker
    except ImportError:
        return
    tracker_cls = resource_tracker.ResourceTracker
    if getattr(tracker_cls, "_kg_shutdown_patch_applied", False):
        return
    original_stop_locked = tracker_cls._stop_locked

    def _safe_stop_locked(self) -> None:
        try:
            original_stop_locked(self)
        except AttributeError:
            pass

    tracker_cls._stop_locked = _safe_stop_locked  # type: ignore[method-assign]
    tracker_cls._kg_shutdown_patch_applied = True


def _configure_embedding_runtime() -> None:
    """Reduce tokenizer/multiprocess side effects during graph embedding build."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    _patch_multiprocess_resource_tracker()


def _release_embedding_model(model: Any) -> None:
    """Drop model references so Windows shutdown does not hit stale resource trackers."""
    import gc

    try:
        del model
    except Exception:
        pass
    gc.collect()


def load_countries_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(current_dir, "countries.json")
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_transcreation_supplement() -> Dict[str, Any]:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(current_dir, "transcreation_supplement.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle) or {}


def load_concept_properties() -> Dict[str, Any]:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(current_dir, "concept_properties.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle) or {}


def load_embedding_profiles() -> Dict[str, Any]:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(current_dir, "embedding_profiles.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle) or {}


def _resolve_profile_key(label: str, profiles_data: Dict[str, Any]) -> Optional[str]:
    from src.reasoning.embedding_text import normalize_alias_key

    aliases = profiles_data.get("aliases") or {}
    if not isinstance(aliases, dict):
        return None
    key = normalize_alias_key(label)
    profile_key = aliases.get(key)
    if profile_key:
        return str(profile_key)
    compact = key.replace(" ", "_")
    if compact in (profiles_data.get("profiles") or {}):
        return compact
    return None


def _apply_embedding_profiles(
    nodes_dict: Dict[str, Dict],
    profiles_data: Dict[str, Any],
    visual_by_label: Dict[str, Dict[str, str]],
) -> int:
    """Attach multi-view embedding_views_text using profiles and visual attributes."""
    from src.reasoning.embedding_text import (
        combined_embedding_text,
        synthesize_embedding_views,
    )

    profiles = profiles_data.get("profiles") or {}
    if not isinstance(profiles, dict) or not profiles:
        return 0
    excluded = _scope_excluded_types()
    applied = 0
    for node in nodes_dict.values():
        if str(node.get("type") or "").upper() in excluded:
            continue
        label = str(node.get("label") or "").strip()
        if not label:
            continue
        profile_key = _resolve_profile_key(label, profiles_data)
        profile_views = profiles.get(profile_key) if profile_key else None
        if not isinstance(profile_views, dict):
            continue
        props = node.get("transcreation_properties")
        props_dict = dict(props) if isinstance(props, dict) else {}
        visual_attrs = visual_by_label.get(label) or visual_by_label.get(label.lower())
        views = synthesize_embedding_views(
            label,
            props=props_dict,
            visual_attrs=visual_attrs if isinstance(visual_attrs, dict) else None,
            profile_views=profile_views,
        )
        node["embedding_views_text"] = views
        node["embedding_text"] = combined_embedding_text(views)
        node["embedding_profile_key"] = profile_key
        applied += 1
    return applied


def _strip_embedding_fields(props: Dict[str, Any]) -> Dict[str, Any]:
    """Keep embedding_text on the node but omit it from transcreation_properties."""
    return {k: v for k, v in props.items() if k != "embedding_text"}


def _resolve_embedding_model(
    properties_catalog: Dict[str, Any],
    mappings: Optional[Dict[str, Any]],
) -> str:
    env_model = str(os.environ.get("KG_EMBEDDING_MODEL") or "").strip()
    if env_model:
        return env_model
    catalog_model = str(properties_catalog.get("embedding_model") or "").strip()
    if catalog_model:
        return catalog_model
    if isinstance(mappings, dict):
        knowledge_meta = mappings.get("knowledge") or {}
        if isinstance(knowledge_meta, dict):
            meta_model = str(knowledge_meta.get("embedding_model") or "").strip()
            if meta_model:
                return meta_model
        scene_inf = mappings.get("scene_inference") or {}
        if isinstance(scene_inf, dict):
            scene_model = str(scene_inf.get("embedding_model") or "").strip()
            if scene_model:
                return scene_model
    return str(_kg_embeddings_block().get("model") or "").strip()


def _embeddings_required(cfg: Optional[Dict[str, Any]] = None) -> bool:
    env_val = str(os.environ.get("KG_EMBEDDINGS_REQUIRED") or "").strip().lower()
    if env_val:
        return env_val in {"1", "true", "yes"}
    emb = _kg_embeddings_block(cfg)
    return bool(emb.get("embeddings_required", True))


def _embeddings_build_enabled(mappings: Optional[Dict[str, Any]]) -> bool:
    skip = str(os.environ.get("KG_SKIP_EMBEDDINGS") or "").strip().lower()
    if skip in {"1", "true", "yes"}:
        return False
    force = str(os.environ.get("KG_EMBEDDINGS_ENABLED") or "").strip().lower()
    if force in {"1", "true", "yes"}:
        return True
    if isinstance(mappings, dict):
        knowledge_meta = mappings.get("knowledge") or {}
        if isinstance(knowledge_meta, dict) and knowledge_meta.get("embedding_build_enabled") is False:
            return False
    return True


def _apply_concept_properties(nodes_dict: Dict[str, Dict], properties_catalog: Dict[str, Any]) -> int:
    """Attach transcreation_properties and embedding_text to nodes from concept_properties.json."""
    from src.reasoning.embedding_text import combined_embedding_text, synthesize_embedding_views

    by_label = properties_catalog.get("by_label") or {}
    if not isinstance(by_label, dict):
        return 0
    applied = 0
    label_index = {
        str(n.get("label") or "").strip().lower(): n
        for n in nodes_dict.values()
        if str(n.get("label") or "").strip()
    }
    for raw_label, props in by_label.items():
        if not isinstance(props, dict):
            continue
        node = label_index.get(str(raw_label).strip().lower())
        if node is None:
            continue
        props_copy = dict(props)
        embedding_text = str(props_copy.pop("embedding_text", "") or "").strip()
        existing = node.get("transcreation_properties")
        merged = dict(existing) if isinstance(existing, dict) else {}
        merged.update(_strip_embedding_fields(props_copy))
        node["transcreation_properties"] = merged
        if embedding_text:
            node["embedding_text"] = embedding_text
        elif not node.get("embedding_text"):
            views = synthesize_embedding_views(str(raw_label), props=merged)
            node["embedding_text"] = combined_embedding_text(views)
        applied += 1
    return applied


def _ensure_embedding_text_on_nodes(
    nodes_dict: Dict[str, Dict],
    visual_by_label: Optional[Dict[str, Dict[str, str]]] = None,
) -> int:
    """Fill multi-view embedding text for nodes without profile-backed views."""
    from src.reasoning.embedding_text import combined_embedding_text, synthesize_embedding_views

    visual_by_label = visual_by_label or {}
    excluded = _scope_excluded_types()
    fallback = _kg_embeddings_block().get("text_fallback") or {}
    visual_tpl = str(fallback.get("visual_template") or "visual appearance of {label}")
    functional_tpl = str(fallback.get("functional_template") or "functional role of {label}")
    filled = 0
    for node in nodes_dict.values():
        if str(node.get("type") or "").upper() in excluded:
            continue
        if node.get("embedding_views_text"):
            continue
        label = str(node.get("label") or "").strip()
        if not label:
            continue
        props = node.get("transcreation_properties")
        props_dict = dict(props) if isinstance(props, dict) else {}
        visual_attrs = visual_by_label.get(label) or visual_by_label.get(label.lower())
        if props_dict or visual_attrs:
            views = synthesize_embedding_views(
                label,
                props=props_dict,
                visual_attrs=visual_attrs if isinstance(visual_attrs, dict) else None,
            )
            node["embedding_views_text"] = views
            node["embedding_text"] = combined_embedding_text(views)
        elif not node.get("embedding_text"):
            node["embedding_text"] = label
            node["embedding_views_text"] = {
                "semantic": label,
                "visual": visual_tpl.format(label=label),
                "functional": functional_tpl.format(label=label),
            }
        filled += 1
    return filled


def _compute_node_embeddings(
    nodes_dict: Dict[str, Dict],
    model_name: str,
    kg_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Encode multi-view embedding text (semantic, visual, functional) per concept node.
    Stores per-view vectors plus a mean-pooled primary embedding for compatibility.
    """
    import numpy as np

    view_names = _embedding_view_names(kg_cfg)
    schema_version = _embedding_schema_version(kg_cfg)
    excluded = _scope_excluded_types(kg_cfg)

    encode_jobs: List[Tuple[str, str, str]] = []
    for node in nodes_dict.values():
        if str(node.get("type") or "").upper() in excluded:
            continue
        label = str(node.get("label") or "").strip()
        if not label:
            continue
        views = node.get("embedding_views_text")
        if isinstance(views, dict) and views:
            for view_name in view_names:
                text = str(views.get(view_name) or "").strip()
                if text:
                    encode_jobs.append((label, view_name, text))
            continue
        text = str(node.get("embedding_text") or "").strip()
        if text:
            encode_jobs.append((label, "semantic", text))

    if not encode_jobs:
        return {
            "schema": schema_version,
            "model": model_name,
            "dimension": 0,
            "node_count": 0,
            "views": list(view_names),
        }

    _configure_embedding_runtime()
    model = None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.warning(
            "sentence-transformers not installed; embedding vectors skipped "
            "(embedding_text still attached to nodes). "
            "Install with: pip install 'sentence-transformers>=2.2.0,<3.0.0' "
            "scikit-learn. In Docker: docker compose build pipeline"
        )
        return {
            "schema": schema_version,
            "model": model_name,
            "dimension": 0,
            "node_count": len({j[0] for j in encode_jobs}),
            "views": list(view_names),
            "vectors_skipped": True,
        }

    label_index = {
        str(n.get("label") or "").strip().lower(): n
        for n in nodes_dict.values()
        if str(n.get("label") or "").strip()
    }
    try:
        model = SentenceTransformer(model_name)
        texts = [job[2] for job in encode_jobs]
        batch_size = int(os.environ.get("KG_EMBEDDING_BATCH_SIZE", "64"))
        vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
        dimension = int(vectors.shape[1]) if hasattr(vectors, "shape") and len(vectors.shape) > 1 else 0
        per_label_views: Dict[str, Dict[str, List[float]]] = defaultdict(dict)
        for (label, view_name, _text), vector in zip(encode_jobs, vectors):
            per_label_views[label][view_name] = [float(x) for x in vector.tolist()]

        node_count = 0
        for label, view_map in per_label_views.items():
            node = label_index.get(label.lower())
            if node is None:
                continue
            node["embedding_views"] = dict(view_map)
            view_matrix = np.array([view_map[v] for v in view_names if v in view_map])
            if view_matrix.size:
                mean_vec = view_matrix.mean(axis=0)
                node["embedding"] = [float(x) for x in mean_vec.tolist()]
            node_count += 1
        logger.info(
            "Computed multi-view embeddings for %d concept nodes (%d views, dim=%d).",
            node_count,
            len(view_names),
            dimension,
        )
        emb_block = _kg_embeddings_block(kg_cfg)
        result = {
            "schema": schema_version,
            "model": model_name,
            "dimension": dimension,
            "node_count": node_count,
            "views": list(view_names),
            "view_weights": dict(emb_block.get("view_weights") or {}),
        }
        return result
    except Exception as exc:
        logger.warning("Node embedding computation failed: %s", exc)
        return {
            "schema": schema_version,
            "model": model_name,
            "dimension": 0,
            "node_count": len({j[0] for j in encode_jobs}),
            "views": list(view_names),
            "error": str(exc),
        }
    finally:
        _release_embedding_model(model)


def _merge_transcreation_supplement(
    nodes_dict: Dict[str, Dict],
    edges: List[Dict[str, Any]],
    category_prefixes: Dict[str, str],
    supplement: Dict[str, Any],
) -> int:
    """
    Attach priority transcreation nodes directly to national culture scopes.
    These nodes are always present even when country attribute lists are truncated.
    """
    added = 0
    for scope_entry in supplement.get("scopes") or []:
        if not isinstance(scope_entry, dict):
            continue
        country_code = str(scope_entry.get("country_code") or "").strip().upper()
        if not country_code:
            continue
        scope_id = f"CU_{country_code}_ROOT"
        if scope_id not in nodes_dict:
            logger.warning("Skipping supplement scope %s: culture node missing.", scope_id)
            continue
        for raw_node in scope_entry.get("nodes") or []:
            if not isinstance(raw_node, dict):
                continue
            label = str(raw_node.get("label") or "").strip()
            node_type = str(raw_node.get("type") or "UNKNOWN").strip().upper()
            if not label:
                continue
            clean_value = _clean_token(label)
            prefix = category_prefixes.get(node_type.lower(), "U")
            if not prefix or prefix == "U":
                prefix_map = {
                    "ARCHITECTURE": "A",
                    "CLOTHING": "C",
                    "FOOD": "F",
                    "FESTIVAL": "E",
                    "ART": "T",
                    "LANDMARK": "L",
                    "ANIMAL": "N",
                    "MYTHOLOGY": "O",
                    "GEOGRAPHY": "R",
                    "HOME_FEATURE": "I",
                }
                prefix = prefix_map.get(node_type, "U")
            node_id = f"{prefix}_{clean_value}"
            if node_id not in nodes_dict:
                node_payload = {
                    "id": node_id,
                    "label": label,
                    "type": node_type,
                }
                visual = raw_node.get("visual_attributes")
                if isinstance(visual, dict):
                    node_payload["visual_attributes"] = visual
                trans_props = raw_node.get("transcreation_properties")
                if isinstance(trans_props, dict):
                    node_payload["transcreation_properties"] = trans_props
                nodes_dict[node_id] = node_payload
            edge = {
                "source": scope_id,
                "target": node_id,
                "relation": _rel_associated_with(),
                "domain": "transcreation",
            }
            if edge not in edges:
                edges.append(edge)
                added += 1
    return added


def _category_prefixes() -> Dict[str, str]:
    return {
        "food": "F",
        "sport": "S",
        "clothing": "C",
        "architecture": "A",
        "landmark": "L",
        "currency": "Y",
        "language": "G",
        "animal": "N",
        "festival": "E",
        "dance": "D",
        "history": "H",
        "geography": "R",
        "music": "M",
        "art": "T",
        "technology": "X",
        "religion": "B",
        "mythology": "O",
        "literature": "W",
        "philosophy": "P",
        "climate": "K",
        "living_style": "V",
        "home_feature": "I",
        "outdoor_activity": "Z",
    }


def _clean_token(value: str) -> str:
    return "".join(c for c in value if c.isalnum() or c.isspace()).strip().upper().replace(" ", "_")


def _add_country_node(nodes_dict: Dict[str, Dict], country: Dict[str, Any]) -> str:
    country_id = f"C_{country['id']}"
    if country_id not in nodes_dict:
        nodes_dict[country_id] = {
            "id": country_id,
            "label": country["label"],
            "type": "COUNTRY",
        }
    return country_id


def _add_culture_node(
    nodes_dict: Dict[str, Dict],
    culture_id: str,
    label: str,
    country_code: str,
    country_label: str,
) -> None:
    if culture_id in nodes_dict:
        return
    nodes_dict[culture_id] = {
        "id": culture_id,
        "label": label,
        "type": "CULTURE",
        "country_id": country_code,
        "country_label": country_label,
    }


def _flatten_attributes(attrs: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for category, values in (attrs or {}).items():
        if not isinstance(values, list):
            continue
        for value in values:
            if value is None:
                continue
            items.append((category, str(value).strip()))
    return items


def _emit_associated_edges(
    nodes_dict: Dict[str, Dict],
    edges: List[Dict[str, Any]],
    category_prefixes: Dict[str, str],
    scope_id: str,
    attrs: Dict[str, List[str]],
    max_edges: int,
) -> None:
    all_attributes = _flatten_attributes(attrs)
    selected = all_attributes[:max_edges]
    created = 0
    for category, value in selected:
        if not value:
            continue
        clean_value = _clean_token(value)
        prefix = category_prefixes.get(category, "U")
        node_id = f"{prefix}_{clean_value}"
        if node_id not in nodes_dict:
            nodes_dict[node_id] = {
                "id": node_id,
                "label": value,
                "type": category.upper(),
            }
        edges.append(
            {
                "source": scope_id,
                "target": node_id,
                "relation": _rel_associated_with(),
                "domain": category,
            }
        )
        created += 1
    while created < max_edges:
        dummy_val = f"Feature {created + 1}"
        dummy_id = f"U_{scope_id}_{created}"
        if dummy_id not in nodes_dict:
            nodes_dict[dummy_id] = {
                "id": dummy_id,
                "label": dummy_val,
                "type": "UNKNOWN",
            }
        edges.append(
            {
                "source": scope_id,
                "target": dummy_id,
                "relation": _rel_associated_with(),
                "domain": "generic",
            }
        )
        created += 1


def _culture_steps_to_country(
    scope_id: str,
    parent_of: Dict[str, str],
    nodes_dict: Dict[str, Dict],
) -> int:
    """Steps along PART_OF until a COUNTRY node; larger means more nested under that country."""
    steps = 0
    visited = set()
    cur = scope_id
    while cur and cur not in visited:
        visited.add(cur)
        parent = parent_of.get(cur)
        if not parent:
            break
        steps += 1
        if nodes_dict.get(parent, {}).get("type") == "COUNTRY":
            break
        cur = parent
    return steps


def _annotate_multistage_topology(
    nodes_dict: Dict[str, Dict],
    edges: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Assign graph_stage, scope chain fields, and aggregate subgraph manifests per country.
    """
    parent_of: Dict[str, str] = {}
    associated_sources: Dict[str, List[str]] = defaultdict(list)

    for edge in edges:
        rel = edge.get("relation") or ""
        src, tgt = edge.get("source"), edge.get("target")
        if not src or not tgt:
            continue
        if rel == _rel_part_of():
            parent_of[src] = tgt
            continue
        associated_sources[tgt].append(src)

    for nid, node in list(nodes_dict.items()):
        ntype = str(node.get("type") or "")
        if ntype == "COUNTRY":
            node["graph_stage"] = 1
            continue
        if ntype == "CULTURE":
            node["graph_stage"] = 2
            pap = parent_of.get(nid)
            if pap:
                node["scope_parent_node_id"] = pap
            continue
        node["graph_stage"] = 3
        culture_sources = [
            s
            for s in associated_sources.get(nid, [])
            if nodes_dict.get(s, {}).get("type") == "CULTURE"
        ]
        if not culture_sources:
            continue
        best = max(
            culture_sources,
            key=lambda cid: (_culture_steps_to_country(cid, parent_of, nodes_dict), len(cid)),
        )
        node["primary_culture_scope_id"] = best

    cultures_by_country: Dict[str, List[str]] = defaultdict(list)
    for nid, node in nodes_dict.items():
        if node.get("type") != "CULTURE":
            continue
        code = str(node.get("country_id") or "").strip().upper()
        if code:
            cultures_by_country[code].append(nid)

    concepts_by_country: Dict[str, set] = defaultdict(set)
    for nid, node in nodes_dict.items():
        if node.get("graph_stage") != 3:
            continue
        pcult = node.get("primary_culture_scope_id")
        if not pcult:
            continue
        pinfo = nodes_dict.get(pcult) or {}
        code = str(pinfo.get("country_id") or "").strip().upper()
        if code:
            concepts_by_country[code].add(nid)

    subgraph_list: List[Dict[str, Any]] = []
    for code in sorted(cultures_by_country.keys()):
        cnode_id = f"C_{code}"
        root_cult = f"CU_{code}_ROOT"
        subgraph_list.append(
            {
                "country_code": code,
                "country_node_id": cnode_id if cnode_id in nodes_dict else None,
                "national_culture_id": root_cult if root_cult in nodes_dict else None,
                "culture_scope_count": len(cultures_by_country[code]),
                "culture_scope_ids": sorted(cultures_by_country[code]),
                "distinct_concept_node_count": len(concepts_by_country[code]),
            }
        )

    return {
        "schema": str(_kg_topology_block().get("schema") or "multistage_subgraph_v1"),
        "stages": list(_kg_topology_block().get("stages") or []),
        "edge_roles": {
            _rel_part_of(): "Child scope is nested under parent (culture or country).",
            _rel_associated_with(): "Concept belongs to a cultural scope subgraph.",
        },
        "subgraphs": subgraph_list,
    }


def _traverse_cultures(
    nodes_dict: Dict[str, Dict],
    edges: List[Dict[str, Any]],
    category_prefixes: Dict[str, str],
    country: Dict[str, Any],
    country_id: str,
    spec: Dict[str, Any],
    parent_scope_id: str,
    path_prefix: str,
) -> None:
    raw_id = str(spec.get("id") or "CULT").strip().upper()
    cult_id = f"CU_{path_prefix}_{raw_id}"
    label = str(spec.get("label") or raw_id)
    _add_culture_node(nodes_dict, cult_id, label, country["id"], country["label"])
    edges.append(
        {
            "source": cult_id,
            "target": parent_scope_id,
            "relation": _rel_part_of(),
        }
    )
    nested_attrs = spec.get("attributes") or {}
    _emit_associated_edges(
        nodes_dict,
        edges,
        category_prefixes,
        cult_id,
        nested_attrs,
        _max_attr_edges_per_culture(),
    )
    for child in spec.get("cultures") or []:
        if isinstance(child, dict):
            _traverse_cultures(
                nodes_dict,
                edges,
                category_prefixes,
                country,
                country_id,
                child,
                parent_scope_id=cult_id,
                path_prefix=f"{path_prefix}_{raw_id}",
            )


def generate_knowledge_graph():
    kg_cfg = _kg_build_config()
    from src.reasoning.kg_settings import build_graph_knowledge_block

    graph_knowledge = build_graph_knowledge_block(kg_cfg)
    countries = load_countries_data()
    category_prefixes = _category_prefixes()

    nodes_dict: Dict[str, Dict] = {}
    edges: List[Dict[str, Any]] = []

    for country in countries:
        country_id = _add_country_node(nodes_dict, country)
        code = str(country["id"]).strip().upper()
        root_culture_id = f"CU_{code}_ROOT"
        _add_culture_node(
            nodes_dict,
            root_culture_id,
            f"{country['label']} (national)",
            country["id"],
            country["label"],
        )
        edges.append(
            {
                "source": root_culture_id,
                "target": country_id,
                "relation": _rel_part_of(),
            }
        )
        attrs = country.get("attributes") or {}
        _emit_associated_edges(
            nodes_dict,
            edges,
            category_prefixes,
            root_culture_id,
            attrs,
            _max_attr_edges_per_culture(),
        )
        for child in country.get("cultures") or []:
            if isinstance(child, dict):
                _traverse_cultures(
                    nodes_dict,
                    edges,
                    category_prefixes,
                    country,
                    country_id,
                    child,
                    parent_scope_id=root_culture_id,
                    path_prefix=code,
                )

    supplement = load_transcreation_supplement()
    supplement_edges = _merge_transcreation_supplement(
        nodes_dict, edges, category_prefixes, supplement
    )
    if supplement_edges:
        logger.info("Merged transcreation supplement: %d priority edges.", supplement_edges)

    concept_props = load_concept_properties()
    props_applied = _apply_concept_properties(nodes_dict, concept_props)
    if props_applied:
        logger.info("Applied transcreation_properties to %d concept nodes.", props_applied)

    output_dir = "data/knowledge_base"
    mappings_path = os.path.join(output_dir, "cultural_mappings.json")
    mappings: Dict[str, Any] = {}
    if os.path.isfile(mappings_path):
        try:
            with open(mappings_path, "r", encoding="utf-8") as handle:
                mappings = json.load(handle) or {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not load cultural_mappings.json for embedding config: %s", exc)

    visual_by_label: Dict[str, Dict[str, str]] = {}
    if isinstance(mappings, dict):
        raw_visual = mappings.get("visual_attributes_by_label") or {}
        if isinstance(raw_visual, dict):
            visual_by_label = {
                str(k).strip(): dict(v)
                for k, v in raw_visual.items()
                if isinstance(v, dict) and str(k).strip()
            }

    profiles_data = load_embedding_profiles()
    profiles_applied = _apply_embedding_profiles(nodes_dict, profiles_data, visual_by_label)
    if profiles_applied:
        logger.info("Applied multi-view embedding profiles to %d concept nodes.", profiles_applied)

    embedding_text_filled = _ensure_embedding_text_on_nodes(nodes_dict, visual_by_label)
    if embedding_text_filled:
        logger.info("Synthesized multi-view embedding text for %d additional concept nodes.", embedding_text_filled)

    embedding_model = _resolve_embedding_model(concept_props, mappings)
    embedding_meta: Dict[str, Any] = {
        "schema": _embedding_schema_version(kg_cfg),
        "model": embedding_model,
        "dimension": 0,
        "node_count": 0,
        "views": list(_embedding_view_names(kg_cfg)),
        "view_weights": dict(_kg_embeddings_block(kg_cfg).get("view_weights") or {}),
    }
    if _embeddings_build_enabled(mappings):
        embedding_meta = _compute_node_embeddings(nodes_dict, embedding_model, kg_cfg=kg_cfg)
        if _embeddings_required(kg_cfg) and not int(embedding_meta.get("node_count") or 0):
            if embedding_meta.get("vectors_skipped"):
                raise RuntimeError(
                    "Embedding build required but sentence-transformers is unavailable. "
                    "Install dependencies or rebuild Docker: docker compose build pipeline"
                )
            raise RuntimeError(
                "Embedding build required but no vectors were produced. "
                "Check logs above for encoding errors."
            )
    else:
        logger.info("KG_SKIP_EMBEDDINGS set; vectors not computed (embedding_text retained).")

    output_data: Dict[str, Any] = {
        "edges": edges,
        "schema_version": str(_kg_knowledge_block(kg_cfg).get("schema_version") or "3"),
        "relation_types": [_rel_associated_with(kg_cfg), _rel_part_of(kg_cfg)],
        "knowledge": graph_knowledge,
        "embeddings": embedding_meta,
    }

    if os.path.isfile(mappings_path):
        try:
            if not mappings:
                with open(mappings_path, "r", encoding="utf-8") as handle:
                    mappings = json.load(handle) or {}
            if mappings.get("label_to_type"):
                output_data["label_to_type"] = mappings["label_to_type"]
            if mappings.get("preferred_substitutions"):
                output_data["preferred_substitutions"] = mappings["preferred_substitutions"]
            if mappings.get("substitution_rules"):
                output_data["substitution_rules"] = mappings["substitution_rules"]
            if mappings.get("approved_mappings"):
                output_data["approved_mappings"] = mappings["approved_mappings"]
            if mappings.get("source_property_inference"):
                output_data["source_property_inference"] = mappings["source_property_inference"]
            if mappings.get("compound_label_resolution"):
                output_data["compound_label_resolution"] = mappings["compound_label_resolution"]
                if isinstance(graph_knowledge, dict):
                    graph_knowledge["compound_label_resolution"] = mappings["compound_label_resolution"]
            apparel_mappings = mappings.get("cross_culture_apparel_mappings")
            if isinstance(apparel_mappings, list) and apparel_mappings:
                output_data["cross_culture_apparel_mappings"] = apparel_mappings
                if isinstance(graph_knowledge, dict):
                    graph_knowledge["cross_culture_apparel_mappings"] = apparel_mappings
            elif mappings.get("cross_culture_clothing"):
                legacy = mappings["cross_culture_clothing"]
                output_data["cross_culture_clothing"] = legacy
                if isinstance(graph_knowledge, dict):
                    graph_knowledge["cross_culture_clothing"] = legacy
            if mappings.get("label_aliases"):
                output_data["label_aliases"] = mappings["label_aliases"]
            if mappings.get("reasoning_knowledge"):
                output_data["reasoning_knowledge"] = mappings["reasoning_knowledge"]
                if isinstance(graph_knowledge, dict):
                    graph_knowledge["reasoning_knowledge"] = mappings["reasoning_knowledge"]
            if mappings.get("scene_inference"):
                output_data["scene_inference"] = mappings["scene_inference"]
            if mappings.get("visual_inference"):
                output_data["visual_inference"] = mappings["visual_inference"]
            if mappings.get("culture_avoid"):
                output_data["culture_avoid"] = mappings["culture_avoid"]
            visual_by_label = mappings.get("visual_attributes_by_label") or {}
            label_aliases = mappings.get("label_aliases") or {}
            label_to_node = {
                str(n.get("label") or "").strip().lower(): n
                for n in nodes_dict.values()
                if str(n.get("label") or "").strip()
            }
            merged_visual = 0
            for label, attrs in visual_by_label.items():
                if not isinstance(attrs, dict):
                    continue
                lookup_labels = [str(label).strip()]
                alias = label_aliases.get(lookup_labels[0]) if isinstance(label_aliases, dict) else None
                if alias:
                    lookup_labels.append(str(alias).strip())
                for lookup in lookup_labels:
                    node = label_to_node.get(lookup.lower())
                    if node is not None:
                        node["visual_attributes"] = attrs
                        merged_visual += 1
                        break
            logger.info(
                "Merged cultural_mappings.json into graph output (%d visual overrides).",
                merged_visual,
            )
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not merge cultural_mappings.json: %s", exc)

    topology_manifest = _annotate_multistage_topology(nodes_dict, edges)
    output_data["topology"] = topology_manifest

    os.makedirs(output_dir, exist_ok=True)
    output_file_json = os.path.join(output_dir, "countries_graph.json")

    from src.reasoning.kg_embedding_store import (
        embeddings_inline_in_json,
        export_embedding_sidecar,
        sidecar_paths_for_graph,
        strip_node_embedding_vectors,
    )

    if embedding_meta.get("node_count"):
        sidecar_fields = export_embedding_sidecar(
            nodes_dict,
            output_file_json,
            embedding_meta,
            graph_knowledge=graph_knowledge,
        )
        embedding_meta.update(sidecar_fields)

    if not embeddings_inline_in_json():
        stripped = 0
        for node in nodes_dict.values():
            if node.get("embedding") or node.get("embedding_views"):
                strip_node_embedding_vectors(node)
                stripped += 1
        if stripped:
            logger.info(
                "Removed inline embedding vectors from %d nodes (sidecar storage; "
                "set KG_EMBEDDINGS_INLINE_JSON=1 to keep vectors in JSON).",
                stripped,
            )

    profiles_src = os.path.join(os.path.dirname(__file__), "embedding_profiles.json")
    profiles_dst = os.path.join(output_dir, "embedding_profiles.json")
    if os.path.isfile(profiles_src):
        shutil.copy2(profiles_src, profiles_dst)

    nodes = list(nodes_dict.values())
    output_data["nodes"] = nodes
    output_data["embeddings"] = embedding_meta
    with open(output_file_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    output_file_jsonl = os.path.join(output_dir, "countries_graph.jsonl")
    topology_line_payload = {"document_kind": "topology_manifest", "topology": topology_manifest}
    with open(output_file_jsonl, "w", encoding="utf-8") as f:
        for node in nodes:
            f.write(json.dumps(node) + "\n")
        for edge in edges:
            f.write(json.dumps(edge) + "\n")
        f.write(json.dumps(topology_line_payload, ensure_ascii=False) + "\n")

    logger.info(
        "Multistage topology: %d country subgraphs.",
        len(topology_manifest.get("subgraphs") or []),
    )
    npz_sidecar, meta_sidecar = sidecar_paths_for_graph(output_file_json)
    logger.info("Successfully generated knowledge graph data:")
    logger.info("  - JSON: %s", output_file_json)
    if os.path.isfile(npz_sidecar):
        logger.info("  - Embeddings (sidecar): %s", npz_sidecar)
        logger.info("  - Embeddings meta: %s", meta_sidecar)
    logger.info("  - JSONL: %s", output_file_jsonl)
    logger.info("Total Nodes: %s", len(nodes))
    logger.info("Total Edges: %s", len(edges))

    try:
        script_dir = os.path.dirname(__file__)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from flag_clip_prompts_builder import write_flag_clip_prompts

        write_flag_clip_prompts()
    except Exception as exc:
        logger.warning("Could not regenerate flag_clip_prompts.json: %s", exc)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )
    _configure_embedding_runtime()
    exit_code = 0
    try:
        generate_knowledge_graph()
        logger.info("Graph generation finished successfully.")
    except Exception:
        exit_code = 1
        raise
    finally:
        for handler in logging.root.handlers[:]:
            try:
                handler.flush()
            except Exception:
                pass
    # Avoid multiprocess ResourceTracker __del__ noise on Windows/Python 3.12 after success.
    if exit_code == 0 and sys.platform == "win32" and sys.version_info >= (3, 12):
        os._exit(0)
