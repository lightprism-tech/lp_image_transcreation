# Knowledge Graph Data

The knowledge graph powers **Stage 2 (Reasoning)**: substitute candidates, avoid lists, and `visual_attributes` for Stage 3.

**Reasoning behavior:** [REASONING.md](REASONING.md) · **Examples:** [README.md#examples](../README.md#examples) · **Design deep-dive:** [HYBRID_KG_IMPLEMENTATION.md](HYBRID_KG_IMPLEMENTATION.md)

## When to regenerate

**Normal runs:** use the bundled `data/knowledge_base/countries_graph.json` — no rebuild required.

| What you changed | Action |
|------------------|--------|
| `cultural_mappings.json` only | Re-run pipeline with `--no-cache` (runtime sidecar; no generator) |
| `scripts/knowledge_graph/countries.json`, `transcreation_supplement.json`, `concept_properties.json`, or `embedding_profiles.json` | `python scripts/knowledge_graph/generator.py`, then pipeline with `--no-cache` |

Fast rebuild (graph structure only, skip embedding vectors):

```bash
# Linux/macOS: export KG_SKIP_EMBEDDINGS=1
# Windows: $env:KG_SKIP_EMBEDDINGS = "1"
python scripts/knowledge_graph/generator.py
```

## Artifacts (`data/knowledge_base/`)

| File | Role |
|------|------|
| `countries_graph.json` | Main graph (tracked; Stage 2 `--kg` default) |
| `cultural_mappings.json` | Sidecar rules (tracked; loaded at runtime) |
| `flag_clip_prompts.json` | Stage 1 CLIP flag prompts (generated) |
| `embedding_profiles.json` | Multi-view embedding text (copied on build) |
| `countries_graph_embeddings.npz` | Embedding vectors (generated; gitignored) |
| `countries_graph_embeddings.meta.json` | Sidecar index (generated; gitignored) |
| `countries_graph.jsonl` | Line-delimited export (generated; gitignored) |

## Dataset overview

The graph merges **countries** (`COUNTRY`), **culture scopes** (`CULTURE`, nested via `PART_OF`), and typed **concept nodes** (e.g. `FOOD`, `SPORT`; linked with `ASSOCIATED_WITH`). Node and edge totals change when `countries.json` is edited; run the generator and open `countries_graph.json` for current counts.

### Multistage subgraph layout (`schema_version` 3)

- **`graph_stage` on nodes**: `1` = `COUNTRY`, `2` = `CULTURE`, `3` = concept entities.
- **Nested cultures**: `PART_OF` edges run child scope toward parent (`CULTURE` or `COUNTRY`).
- **Concepts**: `ASSOCIATED_WITH` from scopes to concepts; **`primary_culture_scope_id`** on concepts picks the **most nested** scope when multiple attach.
- **Culture helpers**: `scope_parent_node_id` on `CULTURE` nodes is the immediate `PART_OF` parent.
- **Top-level `topology`**: `stages`, `edge_roles`, and **`subgraphs`** per country (`culture_scope_ids`, **`distinct_concept_node_count`**).

### JSONL

After one JSON object per **node** and per **edge**, the file ends with one line: **`document_kind`: `topology_manifest`** wrapping the same `topology` block.

### Countries represented (`countries.json`)

1.  **India** (IND)
2.  **United States** (USA)
3.  **Japan** (JPN)
4.  **France** (FRA)
5.  **Italy** (ITA)
6.  **Brazil** (BRA)
7.  **China** (CHN)
8.  **Germany** (DEU)
9.  **Australia** (AUS)
10. **Egypt** (EGY)
11. **Canada** (CAN)
12. **Russia** (RUS)
13. **South Africa** (ZAF)
14. **Mexico** (MEX)
15. **Argentina** (ARG)
16. **Spain** (ESP)
17. **Turkey** (TUR)
18. **Thailand** (THA)
19. **South Korea** (KOR)
20. **Greece** (GRC)

## Data Generation

The data is generated from curated source JSON (`countries.json`, `concept_properties.json`, `transcreation_supplement.json`, `embedding_profiles.json`) merged with `cultural_mappings.json` policy — not from inline Python literals.

### Script location
- **`scripts/knowledge_graph/generator.py`** – generation script
- **`scripts/knowledge_graph/countries.json`** – source country/culture data (edit here)

### Transcreation supplement (priority nodes)

File: **`scripts/knowledge_graph/transcreation_supplement.json`**

Nodes listed here are **always** linked to the national culture scope (`CU_IND_ROOT`, `CU_USA_ROOT`, etc.), even when the main country attribute list hits the per-culture edge cap (75 by default). Use this for wedding, clothing, festival, and symbol assets that Stage 2 must ground reliably.

### Cultural mappings (Stage 2)

File: **`data/knowledge_base/cultural_mappings.json`**

- `label_to_type` – maps noisy perception labels to KB types (e.g. `bride_groom_walking` → `CLOTHING`)
- `preferred_substitutions` – exact label → target culture → target object
- `substitution_rules` – token + type → ranked target list (used before generic type pools)
- `visual_attributes_by_label` – Stage 3 inpainting hints per target label
- `culture_avoid` – extra avoid-list strings per target culture

The generator merges `label_to_type`, `preferred_substitutions`, and visual overrides from `cultural_mappings.json` into `countries_graph.json`. Stage 2 also loads the standalone mappings file at runtime for rules that should apply without regenerating the graph.

Build-time defaults (embedding model, view names, relation types, property-scoring thresholds) live in
[`scripts/knowledge_graph/kg_config.yaml`](../scripts/knowledge_graph/kg_config.yaml). The generator
embeds a `knowledge` snapshot into `countries_graph.json`; runtime ranking overrides are in
`src/reasoning/config/reasoning.yaml` under `hybrid_candidate_ranking`.

## Output formats

The script writes the knowledge graph into **`data/knowledge_base/`** in two formats:

1.  **JSON** (`countries_graph.json`)
    - Standard JSON format with `nodes` and `edges` arrays.
    
    Includes `schema_version`, `topology` (subgraph manifest), merged mapping fields when present, `nodes`, and `edges` using `PART_OF` and `ASSOCIATED_WITH` relations as described above.

2.  **JSONL** (`countries_graph.jsonl`)
    - Line-delimited JSON: one node or one edge per line, then a final **`topology_manifest`** line (`document_kind` + nested `topology`).

    ```jsonl
    {"id": "C_IND", "label": "India", "type": "COUNTRY", "graph_stage": 1}
    {"source": "CU_IND_ROOT", "target": "F_SAMOSA", "relation": "ASSOCIATED_WITH", "domain": "food"}
    {"document_kind":"topology_manifest","topology":{"schema":"multistage_subgraph_v1"}}
    ```
