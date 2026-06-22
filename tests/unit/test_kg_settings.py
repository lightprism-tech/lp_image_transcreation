"""Tests for KG/embedding settings loader."""
from src.reasoning.kg_settings import (
    build_graph_knowledge_block,
    embedding_view_names,
    embedding_view_weights,
    load_kg_config_file,
    property_scoring_defaults,
)


def test_kg_config_file_loads():
    cfg = load_kg_config_file()
    assert cfg.get("embeddings", {}).get("model")
    assert embedding_view_names()


def test_embedding_view_weights_from_policy():
    weights = embedding_view_weights()
    assert weights
    assert abs(sum(weights.values()) - 1.0) < 0.01


def test_build_graph_knowledge_block_includes_scoring():
    block = build_graph_knowledge_block()
    assert block.get("hybrid_ranking_weights")
    assert block.get("property_scoring")
    assert property_scoring_defaults(block)
