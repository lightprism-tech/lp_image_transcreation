# Stage 2: Cultural Reasoning

Decides what to transform, preserve, and rewrite using Stage-1 perception JSON and the knowledge graph.

**Full guide:** [docs/REASONING.md](../../docs/REASONING.md) · **Examples:** [README.md#examples](../../README.md#examples)

## At a glance

| Step | Component |
|------|-----------|
| Dedup | Scene-object NMS (`REASONING_DEDUP_IOU`) |
| Flags | KB fast path — no per-object LLM ([FLAG_TRANSCREATION.md](../../docs/FLAG_TRANSCREATION.md)) |
| Type inference | `signal_resolver` + `cultural_mappings.json` + label cues |
| Decision | **`llm_first`** (default): LLM proposes → KB grounds |
| Edit regions | `edit_region_refiner.py` tightens bboxes when `--image` is available |
| Output | `edit_plan`, `edit_text`, optional `region_replace` |

Use **`kg_first`** when you want the LLM constrained to a hybrid-ranked candidate list.

## Environment

```env
LLM_PROVIDER=groq
LLM_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.3-70b-versatile
REASONING_POLICY_REASONING_STRATEGY=llm_first
```

(`GROQ_API_KEY` is also accepted as an alias for `LLM_API_KEY`.)

Policy file: `src/reasoning/config/reasoning.yaml` (override via `REASONING_POLICY_*`). See [REASONING.md#configuration](../../docs/REASONING.md#configuration).

## CLI

```bash
python src/reasoning/main.py \
  --input data/output/my_run/json/statue_of_liberty_stage1_perception.json \
  --target India \
  --kg data/knowledge_base/countries_graph.json \
  --image data/input/samples/statue_of_liberty.jpg \
  --output data/output/my_run/json/statue_of_liberty_stage2_reasoning.json
```

Full pipeline:

```bash
python src/main.py \
  --img data/input/samples/statue_of_liberty.jpg \
  --target India \
  --output-dir data/output/image-transcreation-outputs \
  --run-name my_run
```

## Knowledge base

Stage 2 loads `countries_graph.json`, `cultural_mappings.json`, and `countries_graph_embeddings.npz` from `data/knowledge_base/`.

Regenerate after editing graph sources:

```bash
python scripts/knowledge_graph/generator.py
```

Details: [docs/knowledge_graph.md](../../docs/knowledge_graph.md)

## Docker

Compose mounts `./data` at `/app/data`. Verify artifacts:

```bash
python scripts/knowledge_graph/verify_kg_artifacts.py
```

Regenerate inside container:

```bash
docker-compose run --rm pipeline python scripts/knowledge_graph/generator.py
```

First embedding run downloads `all-MiniLM-L6-v2` into `/app/cache/huggingface` (persisted via `./cache`).

## Module index

See [REASONING.md#module-map](../../docs/REASONING.md#module-map) for the full file listing (`engine.py`, `flag_reasoning.py`, `signal_resolver.py`, `edit_region_refiner.py`, …).
