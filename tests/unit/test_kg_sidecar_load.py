"""Integration: KnowledgeLoader loads embedding sidecar from generated graph."""
from pathlib import Path

import pytest

from src.reasoning.knowledge_loader import KnowledgeLoader
from src.reasoning.kg_embedding_store import sidecar_paths_for_graph


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parents[2]


def test_loader_reads_embedding_sidecar(project_root):
    graph_path = project_root / "data" / "knowledge_base" / "countries_graph.json"
    npz_path, _meta_path = sidecar_paths_for_graph(str(graph_path))
    if not graph_path.is_file() or not Path(npz_path).is_file():
        pytest.skip("Generated graph or sidecar not present; run generator.py first")

    loader = KnowledgeLoader(str(graph_path))
    assert loader._label_graph_embedding_views
    assert loader._label_graph_embedding_views.get("burger", {}).get("semantic")
    assert loader._graph_embedding_model
