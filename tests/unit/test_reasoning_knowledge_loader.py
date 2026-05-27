"""Pytest for reasoning knowledge_loader: one test per method."""
import json
import pytest

from src.reasoning.knowledge_loader import KnowledgeLoader, REL_PART_OF
from src.reasoning.schemas import CulturalNode


@pytest.fixture
def temp_kg_path(tmp_path):
    data = {
        "nodes": [
            {"id": "C_USA", "label": "USA", "type": "COUNTRY"},
            {"id": "C_IND", "label": "India", "type": "COUNTRY"},
            {"id": "F_BURGER", "label": "Burger", "type": "FOOD"},
            {"id": "F_SUSHI", "label": "Sushi", "type": "FOOD"},
            {"id": "F_CURRY", "label": "Curry", "type": "FOOD"},
        ],
        "edges": [
            {"source": "C_USA", "target": "F_BURGER"},
            {"source": "C_IND", "target": "F_CURRY"},
            {"source": "C_IND", "target": "F_SUSHI"},
        ],
    }
    path = tmp_path / "kg.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_knowledge_loader_init_loads_graph(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    assert len(loader.nodes) == 5


def test_knowledge_loader_init_raises_on_missing_file():
    import pytest
    with pytest.raises(FileNotFoundError):
        KnowledgeLoader("nonexistent_file_12345.json")


def test_knowledge_loader_find_node_by_label(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    node = loader.find_node("Burger")
    assert node is not None
    assert node.label == "Burger"
    assert node.type == "FOOD"
    assert node.id == "F_BURGER"


def test_knowledge_loader_find_node_case_insensitive(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    node = loader.find_node("burger")
    assert node is not None
    assert node.id == "F_BURGER"


def test_knowledge_loader_find_node_missing_returns_none(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    assert loader.find_node("Pizza") is None


def test_knowledge_loader_get_culture_of_node(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    assert loader.get_culture_of_node("F_BURGER") == "USA"
    assert loader.get_culture_of_node("F_CURRY") == "India"


def test_knowledge_loader_get_culture_of_node_unknown_returns_none(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    assert loader.get_culture_of_node("unknown_id") is None


def test_knowledge_loader_get_nodes_by_type_and_culture(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    nodes = loader.get_nodes_by_type_and_culture("FOOD", "India")
    labels = [n.label for n in nodes]
    assert "Curry" in labels
    assert "Sushi" in labels
    assert len(nodes) == 2


def test_knowledge_loader_get_nodes_by_type_and_culture_case_insensitive(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    nodes = loader.get_nodes_by_type_and_culture("FOOD", "india")
    assert len(nodes) == 2


def test_knowledge_loader_get_nodes_by_type_and_culture_unknown_culture(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    nodes = loader.get_nodes_by_type_and_culture("FOOD", "Mars")
    assert nodes == []


def test_knowledge_loader_get_nodes_by_type_and_culture_unknown_type(temp_kg_path):
    loader = KnowledgeLoader(temp_kg_path)
    nodes = loader.get_nodes_by_type_and_culture("VEHICLE", "India")
    assert nodes == []


def test_knowledge_loader_links_uses_links_key(tmp_path):
    """Graph with 'links' instead of 'edges'."""
    data = {
        "nodes": [
            {"id": "C_X", "label": "X", "type": "COUNTRY"},
            {"id": "O1", "label": "Obj", "type": "OBJECT"},
        ],
        "links": [{"source": "C_X", "target": "O1"}],
    }
    path = tmp_path / "kg.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    loader = KnowledgeLoader(str(path))
    assert loader.get_culture_of_node("O1") == "X"


@pytest.fixture
def temp_kg_hierarchy_path(tmp_path):
    data = {
        "nodes": [
            {"id": "C_IND", "label": "India", "type": "COUNTRY"},
            {
                "id": "CU_IND_ROOT",
                "label": "India (national)",
                "type": "CULTURE",
                "country_id": "IND",
                "country_label": "India",
            },
            {
                "id": "CU_IND_RG",
                "label": "Example region",
                "type": "CULTURE",
                "country_id": "IND",
                "country_label": "India",
            },
            {"id": "F_BIRYANI", "label": "Biryani", "type": "FOOD"},
            {"id": "F_DOSA", "label": "Dosa", "type": "FOOD"},
        ],
        "edges": [
            {"source": "CU_IND_ROOT", "target": "C_IND", "relation": REL_PART_OF},
            {"source": "CU_IND_RG", "target": "CU_IND_ROOT", "relation": REL_PART_OF},
            {"source": "CU_IND_ROOT", "target": "F_BIRYANI", "relation": "ASSOCIATED_WITH", "domain": "food"},
            {"source": "CU_IND_RG", "target": "F_DOSA", "relation": "ASSOCIATED_WITH", "domain": "food"},
        ],
    }
    path = tmp_path / "kg_h.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_knowledge_loader_hierarchy_maps_food_to_country(temp_kg_hierarchy_path):
    loader = KnowledgeLoader(temp_kg_hierarchy_path)
    assert loader.get_culture_of_node("F_BIRYANI") == "India"
    assert loader.get_culture_of_node("F_DOSA") == "India"


def test_knowledge_loader_hierarchy_aggregates_foods_by_country(temp_kg_hierarchy_path):
    loader = KnowledgeLoader(temp_kg_hierarchy_path)
    nodes = loader.get_nodes_by_type_and_culture("FOOD", "India")
    labels = {n.label for n in nodes}
    assert labels == {"Biryani", "Dosa"}


def test_get_transcreation_candidates_uses_sidecar_rules(tmp_path):
    kg = {
        "nodes": [
            {"id": "C_IND", "label": "India", "type": "COUNTRY"},
            {"id": "A_MANDAP", "label": "Mandap", "type": "ARCHITECTURE"},
            {"id": "C_SAREE", "label": "Saree", "type": "CLOTHING"},
        ],
        "edges": [
            {"source": "C_IND", "target": "A_MANDAP"},
            {"source": "C_IND", "target": "C_SAREE"},
        ],
    }
    mappings = {
        "substitution_rules": [
            {
                "target_culture": "India",
                "source_type": "CLOTHING",
                "source_tokens": ["bride", "groom"],
                "targets": ["Saree", "Mandap"],
                "min_token_overlap": 1,
            }
        ]
    }
    kg_path = tmp_path / "kg.json"
    kg_path.write_text(json.dumps(kg), encoding="utf-8")
    (tmp_path / "cultural_mappings.json").write_text(json.dumps(mappings), encoding="utf-8")
    loader = KnowledgeLoader(str(kg_path))
    matched = loader.get_transcreation_candidates("bride and groom walking", "CLOTHING", "India")
    assert "Saree" in matched
