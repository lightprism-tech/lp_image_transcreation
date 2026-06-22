"""
Verify knowledge graph artifacts after generator.py (local or Docker).

Usage:
  python scripts/knowledge_graph/verify_kg_artifacts.py
  python scripts/knowledge_graph/verify_kg_artifacts.py data/knowledge_base/countries_graph.json
"""
from __future__ import annotations

import json
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.reasoning.kg_embedding_store import sidecar_paths_for_graph


def main() -> int:
    graph_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(_PROJECT_ROOT, "data", "knowledge_base", "countries_graph.json")
    )
    if not os.path.isfile(graph_path):
        print(f"FAIL: graph not found: {graph_path}")
        return 1

    with open(graph_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    emb = data.get("embeddings") or {}
    npz_path, meta_path = sidecar_paths_for_graph(graph_path)
    errors: list[str] = []

    node_count = int(emb.get("node_count") or 0)
    storage = str(emb.get("storage") or "")
    if node_count <= 0:
        errors.append("embeddings.node_count is 0")
    if emb.get("vectors_skipped"):
        errors.append("embeddings.vectors_skipped is true (sentence-transformers missing at build time)")
    if storage != "sidecar":
        errors.append(f"embeddings.storage expected 'sidecar', got {storage!r}")

    if not os.path.isfile(npz_path):
        errors.append(f"missing sidecar: {npz_path}")
    if not os.path.isfile(meta_path):
        errors.append(f"missing meta: {meta_path}")

    inline_vectors = sum(
        1 for n in (data.get("nodes") or []) if n.get("embedding") or n.get("embedding_views")
    )
    if inline_vectors and os.environ.get("KG_EMBEDDINGS_INLINE_JSON", "0") not in {"1", "true", "yes"}:
        errors.append(f"{inline_vectors} nodes still have inline vectors (expected sidecar-only)")

    text_nodes = sum(1 for n in (data.get("nodes") or []) if n.get("embedding_views_text"))
    burger = next((n for n in (data.get("nodes") or []) if n.get("label") == "Burger"), None)

    print(f"Graph: {graph_path}")
    print(f"Embeddings meta: {json.dumps(emb, indent=2)}")
    print(f"Sidecar npz: {npz_path} ({'ok' if os.path.isfile(npz_path) else 'missing'})")
    print(f"Nodes with embedding_views_text: {text_nodes}")
    if burger:
        print(f"Burger views: {list((burger.get('embedding_views_text') or {}).keys())}")

    try:
        import sentence_transformers  # noqa: F401

        print(f"sentence-transformers: ok ({sentence_transformers.__version__})")
    except ImportError:
        print("sentence-transformers: NOT installed (runtime will encode on the fly if installed later)")

    if errors:
        print("FAIL:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("OK: knowledge graph artifacts are valid for hybrid KG.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
