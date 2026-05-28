# Stage 2: Cultural Reasoning

Decides **what** to transform, **what** to preserve, and **how** to rewrite OCR text using Stage-1 perception output and the cultural knowledge graph.

**Full documentation:** [docs/REASONING.md](../../docs/REASONING.md)  
**Before/after pipeline runs (India):** [README.md#examples](../../README.md#examples)

## Quick summary

| Step | Component |
|------|-----------|
| Dedup | Scene-object NMS before LLM (`REASONING_DEDUP_IOU`) |
| Type inference | `signal_resolver` + `cultural_mappings.json` + label cues + KB tokens |
| Decision | **KG-first** (default) with hybrid candidate ranking, then **LLM** picks from list |
| Grounding | **KG** supplies ranked catalog + `visual_attributes` for Stage 3 |
| Output | `edit_plan`, `edit_text`, optional `region_replace` |

Default strategy is **`kg_first`** with **`hybrid_candidate_ranking`**: the knowledge graph builds and ranks substitutes; the LLM chooses from that list.

## LLM providers

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key
LLM_MODEL=llama-3.3-70b-versatile
```

Override strategy:

```env
REASONING_POLICY_REASONING_STRATEGY=llm_first   # override default kg_first
```

All policy keys: `src/reasoning/config/reasoning.yaml` and [docs/REASONING.md](../../docs/REASONING.md#configuration).

## CLI

```bash
python src/reasoning/main.py \
  --input data/output/image-transcreation-outputs/my_run/json/statue_of_liberty_stage1_perception.json \
  --target India \
  --kg data/knowledge_base/countries_graph.json \
  --output data/output/image-transcreation-outputs/my_run/json/statue_of_liberty_stage2_reasoning.json
```

Via full pipeline:

```bash
python src/main.py \
  --img data/input/samples/statue_of_liberty.jpg \
  --target India \
  --output-dir data/output/image-transcreation-outputs \
  --run-name my_run
```

## Input / output

- **Input:** Stage-1 JSON (`objects`, `text`, `scene`, `image_type`, bboxes).
- **Output:** Adapted scene graph plus `edit_plan` (`transformations`, `preservations`, `target_culture`), optional `edit_text` and `region_replace`.

`original_object` in transformations always matches the **perception label** (not a KB node name).

## Modules

| File | Role |
|------|------|
| `engine.py` | Core policy, NMS dedup, parallel LLM, `llm_first` / `kg_first`, plan generation |
| `signal_resolver.py` | Type inference, substitution fitness, person-region routing |
| `knowledge_loader.py` | Graph + `cultural_mappings.json`, candidates, embeddings, avoid lists |
| `llm_client.py` | Groq/OpenAI JSON reasoning calls (Retry-After aware) |
| `policy_config.py` | YAML + `REASONING_POLICY_*` env |
| `config/reasoning.yaml` | Policy and prompt templates |
| `schemas.py` | Pydantic models |

## Performance tuning

```env
REASONING_MAX_WORKERS=4          # parallel object LLM calls
REASONING_CALL_INTERVAL_S=0.35   # rate-limit spacing between calls
REASONING_DEDUP_IOU=0.45         # drop overlapping scene objects before reasoning
```

Mappings file: `data/knowledge_base/cultural_mappings.json` (see [docs/knowledge_graph.md](../../docs/knowledge_graph.md)).

## Knowledge graph artifacts (long-term layout)

| File | Contents |
|------|----------|
| `countries_graph.json` | Graph structure, `transcreation_properties`, **embedding text** (no float vectors by default) |
| `countries_graph_embeddings.npz` | Precomputed semantic / visual / functional vectors |
| `countries_graph_embeddings.meta.json` | Model name, dimension, node count |
| `cultural_mappings.json` | Approved mappings, substitution rules |
| `embedding_profiles.json` | Curated multi-view text (copied on graph regen) |

Regenerate after property or profile changes:

```bash
python scripts/knowledge_graph/generator.py
```

Set `KG_EMBEDDINGS_INLINE_JSON=1` only if you need vectors inside JSON (large files; not recommended for git).

## Docker

The pipeline image mounts `./data` at `/app/data`. Stage 2 loads:

- `/app/data/knowledge_base/countries_graph.json`
- `/app/data/knowledge_base/countries_graph_embeddings.npz` (required when JSON has no inline vectors)

`docker-compose.yml` also mounts `./scripts/knowledge_graph` for profiles and optional in-container regen:

```bash
docker compose run --rm pipeline python scripts/knowledge_graph/generator.py
docker compose run --rm pipeline python src/main.py --img /app/data/input/samples/burger.jpg --target India
```

First embedding run downloads `all-MiniLM-L6-v2` into `/app/cache/huggingface` (persisted via the `./cache` volume).

### Verify artifacts

```bash
python scripts/knowledge_graph/verify_kg_artifacts.py
```

After changing `requirements.txt`, rebuild the image:

```bash
docker compose build pipeline
```
