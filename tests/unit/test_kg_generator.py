"""Tests for knowledge graph generation and transcreation supplement."""
import json
from pathlib import Path

import pytest

from scripts.knowledge_graph.generator import generate_knowledge_graph, load_transcreation_supplement


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parents[2]


def test_transcreation_supplement_loads(project_root):
    supplement = load_transcreation_supplement()
    assert supplement.get("scopes")
    india = next(
        (s for s in supplement["scopes"] if s.get("country_code") == "IND"),
        None,
    )
    assert india is not None
    labels = {n["label"] for n in india.get("nodes", [])}
    assert "Mandap" in labels
    assert "Indian Wedding" in labels
    assert "Pret" in labels


def test_generated_graph_includes_supplement_nodes(project_root, tmp_path, monkeypatch):
    out_dir = tmp_path / "kb"
    out_dir.mkdir()
    mappings_src = project_root / "data" / "knowledge_base" / "cultural_mappings.json"
    if mappings_src.is_file():
        (out_dir / "cultural_mappings.json").write_text(
            mappings_src.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    monkeypatch.chdir(project_root)
    monkeypatch.setenv("KG_MAX_ATTRS_PER_CULTURE", "75")

    original_makedirs = __import__("os").makedirs
    original_join = __import__("os").path.join

    def _join(*parts):
        if parts and parts[0] == "data/knowledge_base":
            return str(out_dir / (parts[1] if len(parts) > 1 else ""))
        return original_join(*parts)

    monkeypatch.setattr("scripts.knowledge_graph.generator.os.makedirs", lambda *a, **k: None)
    monkeypatch.setattr("scripts.knowledge_graph.generator.os.path.join", _join)

    generate_knowledge_graph()

    graph_path = out_dir / "countries_graph.json"
    assert graph_path.is_file()
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    labels = {n.get("label") for n in data.get("nodes", []) if n.get("label")}
    assert "Mandap" in labels
    assert "Wedding Mandap" in labels
    assert "Indian Wedding" in labels
    assert "Kimono" in labels
    assert data.get("label_to_type")
    mandap_node = next(n for n in data["nodes"] if n.get("label") == "Mandap")
    assert mandap_node.get("visual_attributes")
    vada_node = next((n for n in data["nodes"] if n.get("label") == "Vada Pav"), None)
    if vada_node is not None:
        props = vada_node.get("transcreation_properties") or {}
        assert props.get("format") == "Handheld"
        assert "street_food" in (props.get("contexts") or [])
        assert vada_node.get("embedding_text")
    burger_node = next((n for n in data["nodes"] if n.get("label") == "Burger"), None)
    if burger_node is not None:
        assert burger_node.get("embedding_text")
    emb = data.get("embeddings") or {}
    assert emb.get("schema") == "node_embedding_v2_multiview"
    if emb.get("node_count", 0) > 0:
        assert emb.get("storage") == "sidecar"
        npz_path = out_dir / "countries_graph_embeddings.npz"
        assert npz_path.is_file()
    if burger_node is not None:
        assert burger_node.get("embedding_views_text")
        assert not burger_node.get("embedding_views"), "vectors should live in sidecar only"
    arch_node = next((n for n in data["nodes"] if n.get("label") == "Decorative Festival Arch"), None)
    assert arch_node is not None


def test_generated_graph_has_multistage_topology(project_root, tmp_path, monkeypatch):
    out_dir = tmp_path / "kb2"
    out_dir.mkdir()
    mappings_src = project_root / "data" / "knowledge_base" / "cultural_mappings.json"
    if mappings_src.is_file():
        (out_dir / "cultural_mappings.json").write_text(
            mappings_src.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    monkeypatch.chdir(project_root)
    monkeypatch.setenv("KG_MAX_ATTRS_PER_CULTURE", "75")

    original_join = __import__("os").path.join

    def _join(*parts):
        if parts and parts[0] == "data/knowledge_base":
            return str(out_dir / (parts[1] if len(parts) > 1 else ""))
        return original_join(*parts)

    monkeypatch.setattr("scripts.knowledge_graph.generator.os.makedirs", lambda *a, **k: None)
    monkeypatch.setattr("scripts.knowledge_graph.generator.os.path.join", _join)

    generate_knowledge_graph()

    data = json.loads((out_dir / "countries_graph.json").read_text(encoding="utf-8"))
    assert data.get("schema_version") == "3"
    topo = data.get("topology") or {}
    assert topo.get("schema") == "multistage_subgraph_v1"
    assert isinstance(topo.get("stages"), list)
    subs = topo.get("subgraphs") or []
    assert subs
    ind = next(s for s in subs if s.get("country_code") == "IND")
    assert ind.get("national_culture_id") == "CU_IND_ROOT"
    assert ind.get("culture_scope_count", 0) >= 1
    dosa = next(n for n in data["nodes"] if n.get("label") == "Dosa")
    assert dosa.get("graph_stage") == 3
    assert dosa.get("primary_culture_scope_id", "").startswith("CU_")

    jsonl_lines = (out_dir / "countries_graph.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(jsonl_lines[-1])
    assert last.get("document_kind") == "topology_manifest"
    assert last.get("topology", {}).get("schema") == "multistage_subgraph_v1"
