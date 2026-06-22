"""
Knowledge graph embedding sidecar: vectors in compressed .npz, text stays in graph JSON.

Long-term layout (Docker-friendly, mounted under data/knowledge_base/):
  - countries_graph.json          graph structure + embedding_views_text (no float vectors)
  - countries_graph_embeddings.npz   float32 matrices keyed by node id
  - countries_graph_embeddings.meta.json
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


def view_names(
    embedding_meta: Optional[Dict[str, Any]] = None,
    graph_knowledge: Optional[Dict[str, Any]] = None,
) -> List[str]:
    from src.reasoning.kg_settings import embedding_view_names, kg_section

    names = embedding_view_names(graph_embeddings=embedding_meta)
    if names:
        return names
    emb = kg_section("embeddings", graph_knowledge=graph_knowledge)
    views = emb.get("views")
    if isinstance(views, list) and views:
        return [str(v) for v in views]
    return []


def _sidecar_schema(graph_knowledge: Optional[Dict[str, Any]] = None) -> str:
    from src.reasoning.kg_settings import kg_section

    emb = kg_section("embeddings", graph_knowledge=graph_knowledge)
    return str(emb.get("sidecar_schema") or "kg_embedding_sidecar_v1")


def _sidecar_basename(graph_knowledge: Optional[Dict[str, Any]] = None) -> str:
    from src.reasoning.kg_settings import kg_section

    emb = kg_section("embeddings", graph_knowledge=graph_knowledge)
    return str(emb.get("sidecar_basename") or "countries_graph_embeddings")


def _scope_excluded_types(graph_knowledge: Optional[Dict[str, Any]] = None) -> Set[str]:
    from src.reasoning.kg_settings import kg_section

    knowledge = kg_section("knowledge", graph_knowledge=graph_knowledge)
    raw = knowledge.get("scope_excluded_node_types")
    if isinstance(raw, list) and raw:
        return {str(t).strip().upper() for t in raw if str(t).strip()}
    return {"COUNTRY", "CULTURE"}


def embeddings_inline_in_json() -> bool:
    value = str(os.environ.get("KG_EMBEDDINGS_INLINE_JSON") or "").strip().lower()
    return value in {"1", "true", "yes"}


def sidecar_paths_for_graph(
    graph_path: str,
    graph_knowledge: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    directory = os.path.dirname(os.path.abspath(graph_path))
    base = os.path.join(directory, _sidecar_basename(graph_knowledge))
    return f"{base}.npz", f"{base}.meta.json"


def strip_node_embedding_vectors(node: Dict[str, Any]) -> None:
    node.pop("embedding", None)
    node.pop("embedding_views", None)


def export_embedding_sidecar(
    nodes_dict: Dict[str, Dict[str, Any]],
    graph_path: str,
    embedding_meta: Dict[str, Any],
    graph_knowledge: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Write embedding vectors to .npz + .meta.json next to the graph file.
    Returns metadata fields to merge into graph['embeddings'].
    """
    import numpy as np

    active_views = view_names(embedding_meta=embedding_meta, graph_knowledge=graph_knowledge)
    view_set = set(active_views)
    excluded_types = _scope_excluded_types(graph_knowledge)

    npz_path, meta_path = sidecar_paths_for_graph(graph_path, graph_knowledge=graph_knowledge)
    rows: List[Tuple[str, Dict[str, List[float]]]] = []

    for node in nodes_dict.values():
        if str(node.get("type") or "").upper() in excluded_types:
            continue
        node_id = str(node.get("id") or "").strip()
        if not node_id:
            continue
        raw_views = node.get("embedding_views")
        if not isinstance(raw_views, dict) or not raw_views:
            continue
        view_map = {
            str(view): [float(x) for x in vec]
            for view, vec in raw_views.items()
            if isinstance(vec, list) and vec and str(view) in view_set
        }
        if view_map:
            rows.append((node_id, view_map))

    if not rows:
        return {"storage": "none", "node_count": 0}

    rows.sort(key=lambda item: item[0])
    node_ids = np.array([row[0] for row in rows], dtype=object)
    payload: Dict[str, Any] = {"node_ids": node_ids}
    dimension = int(embedding_meta.get("dimension") or 0)

    for view in active_views:
        matrix_rows: List[List[float]] = []
        for _nid, view_map in rows:
            vec = view_map.get(view)
            if vec is None:
                if dimension <= 0 and matrix_rows:
                    dimension = len(matrix_rows[0])
                matrix_rows.append([0.0] * dimension)
            else:
                if dimension <= 0:
                    dimension = len(vec)
                matrix_rows.append(vec)
        if matrix_rows:
            payload[view] = np.asarray(matrix_rows, dtype=np.float32)

    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    np.savez_compressed(npz_path, **payload)

    meta = {
        "schema": _sidecar_schema(graph_knowledge),
        "model": embedding_meta.get("model"),
        "dimension": dimension,
        "views": list(active_views),
        "node_count": len(rows),
        "graph_embedding_schema": embedding_meta.get("schema"),
        "npz_file": os.path.basename(npz_path),
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    logger.info(
        "Wrote embedding sidecar: %s (%d nodes, dim=%s)",
        npz_path,
        len(rows),
        dimension,
    )
    return {
        "storage": "sidecar",
        "sidecar_npz": os.path.basename(npz_path),
        "sidecar_meta": os.path.basename(meta_path),
        "node_count": len(rows),
        "dimension": dimension,
    }


def load_embedding_sidecar(
    graph_path: str,
    graph_knowledge: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, List[float]]]]:
    """
    Load vectors keyed by graph node id.
    Returns (meta dict, node_id -> {view: vector}).
    """
    npz_path, meta_path = sidecar_paths_for_graph(graph_path, graph_knowledge=graph_knowledge)
    if not os.path.isfile(npz_path):
        return {}, {}

    meta: Dict[str, Any] = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle) or {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read embedding sidecar meta %s: %s", meta_path, exc)

    active_views = view_names(embedding_meta=meta, graph_knowledge=graph_knowledge)

    try:
        import numpy as np

        archive = np.load(npz_path, allow_pickle=True)
        node_ids = [str(x) for x in archive["node_ids"].tolist()]
        by_node_id: Dict[str, Dict[str, List[float]]] = {}
        for index, node_id in enumerate(node_ids):
            views: Dict[str, List[float]] = {}
            for view in active_views:
                if view not in archive.files:
                    continue
                row = archive[view][index]
                views[view] = [float(x) for x in row.tolist()]
            if views:
                by_node_id[node_id] = views
        return meta, by_node_id
    except Exception as exc:
        logger.warning("Could not load embedding sidecar %s: %s", npz_path, exc)
        return meta, {}
