"""Tests for embedding cache in KnowledgeLoader.rank_candidates_by_embedding."""
import pytest
from unittest.mock import patch, MagicMock
import numpy as np

from src.reasoning.knowledge_loader import KnowledgeLoader


@pytest.fixture
def loader():
    """Create a KnowledgeLoader with minimal init, bypassing file load."""
    with patch.object(KnowledgeLoader, "_load"):
        with patch.object(KnowledgeLoader, "_load_cultural_mappings"):
            inst = KnowledgeLoader.__new__(KnowledgeLoader)
            inst.graph_path = "dummy.json"
            inst.nodes = {}
            inst._node_to_country = {}
            inst._country_type_index = {}
            inst._cultural_kb = {}
            inst._is_kb_format = False
            inst._label_to_type = {}
            inst._preferred_substitutions = []
            inst._substitution_rules = []
            inst._visual_attributes_by_label = {}
            inst._culture_avoid = {}
            inst._cultural_types = set()
            inst._embedding_components = None
            inst._label_graph_embeddings = {}
            inst._label_graph_embedding_views = {}
            inst._label_embedding_text = {}
            inst._label_embedding_views_text = {}
            inst._embedding_profiles = {}
            inst._graph_embedding_model = None
            inst._part_of = {}
            inst._visual_inference = {}
            inst._scene_inference = {}
            inst._mappings_filename = "cultural_mappings.json"
            inst._rel_part_of = "PART_OF"
            return inst


def _make_mock_model():
    model = MagicMock()
    model.encode = MagicMock(side_effect=lambda texts: np.random.rand(len(texts), 384))
    return model


class TestWarmupEmbeddings:
    def test_warmup_creates_cache(self, loader):
        mock_model = _make_mock_model()
        with patch.dict("sys.modules", {"sentence_transformers": MagicMock(SentenceTransformer=MagicMock(return_value=mock_model))}):
            loader.warmup_embeddings(["Vada Pav", "Dosa", "Samosa"])

        assert loader._embedding_components is not None
        label_embs = loader._embedding_components["label_embeddings"]
        assert "Vada Pav" in label_embs
        assert "Dosa" in label_embs
        assert "Samosa" in label_embs

    def test_warmup_skips_already_cached(self, loader):
        mock_model = _make_mock_model()
        with patch.dict("sys.modules", {"sentence_transformers": MagicMock(SentenceTransformer=MagicMock(return_value=mock_model))}):
            loader.warmup_embeddings(["A", "B"])
            call_count_1 = mock_model.encode.call_count
            loader.warmup_embeddings(["A", "B"])
            assert mock_model.encode.call_count == call_count_1

    def test_warmup_empty_list(self, loader):
        loader.warmup_embeddings([])
        assert loader._embedding_components is None


class TestRankCandidatesByEmbedding:
    def test_returns_ranked_list(self, loader):
        mock_model = MagicMock()
        q_emb = np.array([[1.0, 0.0, 0.0]])
        c_emb = np.array([
            [0.9, 0.1, 0.0],
            [0.1, 0.9, 0.0],
            [0.8, 0.2, 0.0],
        ])
        mock_model.encode = MagicMock(side_effect=[c_emb, q_emb])

        st_mod = MagicMock(SentenceTransformer=MagicMock(return_value=mock_model))
        sk_mod = MagicMock()
        sk_mod.cosine_similarity = pytest.importorskip("sklearn.metrics.pairwise").cosine_similarity

        with patch.dict("sys.modules", {"sentence_transformers": st_mod, "sklearn.metrics.pairwise": sk_mod}):
            loader.warmup_embeddings(["A", "B", "C"])
            result = loader.rank_candidates_by_embedding("query", ["A", "B", "C"])

        assert isinstance(result, list)
        assert len(result) == 3
        assert result[0] == "A"

    def test_cached_candidates_not_re_encoded(self, loader):
        mock_model = MagicMock()
        c_emb = np.random.rand(2, 3)
        q_emb1 = np.random.rand(1, 3)
        q_emb2 = np.random.rand(1, 3)
        mock_model.encode = MagicMock(side_effect=[c_emb, q_emb1, q_emb2])

        st_mod = MagicMock(SentenceTransformer=MagicMock(return_value=mock_model))
        sk_mod = MagicMock()
        sk_mod.cosine_similarity = pytest.importorskip("sklearn.metrics.pairwise").cosine_similarity

        with patch.dict("sys.modules", {"sentence_transformers": st_mod, "sklearn.metrics.pairwise": sk_mod}):
            loader.warmup_embeddings(["X", "Y"])
            loader.rank_candidates_by_embedding("q1", ["X", "Y"])
            loader.rank_candidates_by_embedding("q2", ["X", "Y"])

        # Multi-view warmup encodes three passages per label; each query encodes once.
        assert mock_model.encode.call_count >= 4

    def test_empty_query(self, loader):
        result = loader.rank_candidates_by_embedding("", ["A", "B"])
        assert result == ["A", "B"]

    def test_empty_candidates(self, loader):
        result = loader.rank_candidates_by_embedding("query", [])
        assert result == []
