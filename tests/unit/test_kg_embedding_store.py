"""Tests for KG embedding sidecar export/load."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.reasoning.kg_embedding_store import (
    export_embedding_sidecar,
    load_embedding_sidecar,
    sidecar_paths_for_graph,
    strip_node_embedding_vectors,
)


def test_export_and_load_roundtrip(tmp_path):
    graph_path = tmp_path / "countries_graph.json"
    graph_path.write_text("{}", encoding="utf-8")
    nodes = {
        "F_BURGER": {
            "id": "F_BURGER",
            "label": "Burger",
            "type": "FOOD",
            "embedding_views": {
                "semantic": [1.0, 0.0],
                "visual": [0.0, 1.0],
                "functional": [1.0, 1.0],
            },
            "embedding": [0.5, 0.5],
        }
    }
    meta = {"schema": "test", "model": "test-model", "dimension": 2, "node_count": 1}
    export_embedding_sidecar(nodes, str(graph_path), meta)

    npz_path, meta_path = sidecar_paths_for_graph(str(graph_path))
    assert Path(npz_path).is_file()
    assert Path(meta_path).is_file()

    loaded_meta, by_id = load_embedding_sidecar(str(graph_path))
    assert by_id["F_BURGER"]["semantic"] == [1.0, 0.0]
    assert loaded_meta.get("node_count") == 1

    strip_node_embedding_vectors(nodes["F_BURGER"])
    assert "embedding" not in nodes["F_BURGER"]
    assert "embedding_views" not in nodes["F_BURGER"]


def test_load_missing_sidecar_returns_empty(tmp_path):
    graph_path = tmp_path / "countries_graph.json"
    graph_path.write_text("{}", encoding="utf-8")
    meta, by_id = load_embedding_sidecar(str(graph_path))
    assert by_id == {}
    assert meta == {}
