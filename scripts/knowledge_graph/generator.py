import json
import logging
import os
import pickle
from collections import defaultdict
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

REL_ASSOCIATED_WITH = "ASSOCIATED_WITH"
REL_PART_OF = "PART_OF"

STAGE_DEFINITIONS: List[Dict[str, Any]] = [
    {"stage": 1, "role": "macro", "description": "Territorial anchor"},
    {"stage": 2, "role": "meso", "description": "Culture subgraph scopes (national and nested regional)"},
    {"stage": 3, "role": "micro", "description": "Domain concepts linked to scopes"},
]

# Limit attribute edges per culture scope (override with KG_MAX_ATTRS_PER_CULTURE).
_MAX_ATTR_EDGES_PER_CULTURE_NODE = int(
    os.environ.get("KG_MAX_ATTRS_PER_CULTURE", "75")
)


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
                nodes_dict[node_id] = node_payload
            edge = {
                "source": scope_id,
                "target": node_id,
                "relation": REL_ASSOCIATED_WITH,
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
                "relation": REL_ASSOCIATED_WITH,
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
                "relation": REL_ASSOCIATED_WITH,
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
        if rel == REL_PART_OF:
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
        "schema": "multistage_subgraph_v1",
        "stages": STAGE_DEFINITIONS,
        "edge_roles": {
            REL_PART_OF: "Child scope is nested under parent (culture or country).",
            REL_ASSOCIATED_WITH: "Concept belongs to a cultural scope subgraph.",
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
            "relation": REL_PART_OF,
        }
    )
    nested_attrs = spec.get("attributes") or {}
    _emit_associated_edges(
        nodes_dict,
        edges,
        category_prefixes,
        cult_id,
        nested_attrs,
        _MAX_ATTR_EDGES_PER_CULTURE_NODE,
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
                "relation": REL_PART_OF,
            }
        )
        attrs = country.get("attributes") or {}
        _emit_associated_edges(
            nodes_dict,
            edges,
            category_prefixes,
            root_culture_id,
            attrs,
            _MAX_ATTR_EDGES_PER_CULTURE_NODE,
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

    output_data: Dict[str, Any] = {
        "edges": edges,
        "schema_version": "3",
        "relation_types": [REL_ASSOCIATED_WITH, REL_PART_OF],
    }

    output_dir = "data/knowledge_base"
    mappings_path = os.path.join(output_dir, "cultural_mappings.json")
    if os.path.isfile(mappings_path):
        try:
            with open(mappings_path, "r", encoding="utf-8") as handle:
                mappings = json.load(handle) or {}
            if mappings.get("label_to_type"):
                output_data["label_to_type"] = mappings["label_to_type"]
            if mappings.get("preferred_substitutions"):
                output_data["preferred_substitutions"] = mappings["preferred_substitutions"]
            if mappings.get("substitution_rules"):
                output_data["substitution_rules"] = mappings["substitution_rules"]
            visual_by_label = mappings.get("visual_attributes_by_label") or {}
            label_to_node = {
                str(n.get("label") or "").strip().lower(): n
                for n in nodes_dict.values()
                if str(n.get("label") or "").strip()
            }
            for label, attrs in visual_by_label.items():
                if not isinstance(attrs, dict):
                    continue
                node = label_to_node.get(str(label).strip().lower())
                if node is not None:
                    node["visual_attributes"] = attrs
            logger.info(
                "Merged cultural_mappings.json into graph output (%d visual overrides).",
                len(visual_by_label),
            )
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not merge cultural_mappings.json: %s", exc)

    topology_manifest = _annotate_multistage_topology(nodes_dict, edges)
    output_data["topology"] = topology_manifest

    nodes = list(nodes_dict.values())
    output_data["nodes"] = nodes
    os.makedirs(output_dir, exist_ok=True)

    output_file_json = os.path.join(output_dir, "countries_graph.json")
    with open(output_file_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    output_file_pkl = os.path.join(output_dir, "countries_graph.pkl")
    with open(output_file_pkl, "wb") as f:
        pickle.dump(output_data, f)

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
    logger.info("Successfully generated knowledge graph data:")
    logger.info("  - JSON: %s", output_file_json)
    logger.info("  - Pickle: %s", output_file_pkl)
    logger.info("  - JSONL: %s", output_file_jsonl)
    logger.info("Total Nodes: %s", len(nodes))
    logger.info("Total Edges: %s", len(edges))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )
    generate_knowledge_graph()
