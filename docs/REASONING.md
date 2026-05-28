# Stage 2: Cultural Reasoning

Stage 2 turns Stage-1 perception JSON plus a target culture into an **edit plan**: object transformations, preservations, OCR text rewrites, and optional infographic `region_replace` actions.

It uses a **hybrid LLM + knowledge graph (KG)** design: the LLM supplies contextual judgment; the KG supplies a catalog of culturally valid substitutes, avoid lists, style priors, and visual attributes for Stage 3.

### Repo examples (target: India)

| Input | Stage 2 JSON (after a full run) | Notable `edit_plan` substitution |
|-------|----------------------------------|----------------------------------|
| `data/input/samples/statue_of_liberty.jpg` | `data/output/image-transcreation-outputs/my_run/json/statue_of_liberty_stage2_reasoning.json` | `arafed_statue_liberty` → **Tirupati Balaji idol** |
| `data/input/samples/DataSet/Lifestyle/School.png` | `data/output/image-transcreation-outputs/School/json/School_stage2_reasoning.json` | Student region → **Kurta** (among other transforms) |

Commands and before/after images: [README.md#examples](../README.md#examples) · thumbnails in [`assets/examples/`](../assets/examples/).

---

## End-to-end flow

```mermaid
sequenceDiagram
  participant S1 as Stage 1 Perception
  participant R as Reasoning engine
  participant LLM as LLM (Groq/OpenAI)
  participant KG as Knowledge graph
  participant S3 as Stage 3 Realization

  S1->>R: Scene graph (objects, OCR, bboxes)
  R->>R: Infer object type (label cues, KB tokens)
  R->>LLM: Scene + object context
  LLM->>R: transform/preserve + suggested target
  R->>KG: Ground target to catalog node
  KG->>R: Valid label + visual_attributes
  R->>S3: edit_plan JSON
```

---

## Reasoning strategies

Controlled by `policy.reasoning_strategy` in `src/reasoning/config/reasoning.yaml` (override with `REASONING_POLICY_REASONING_STRATEGY` in `.env`).

### `kg_first` (default)

1. **KG** builds the candidate list for `target_culture` + object type (avoid-list filtering, approved mappings, **hybrid property + embedding ranking**).
2. **LLM** must pick from that list (prompt includes "you MUST choose one of these if you transform").
3. Normalization snaps free-text LLM output back to a KB candidate.

**When to use:** Default production behavior — maximum catalog safety and explainable ranking via `hybrid_candidate_ranking` in `reasoning.yaml`.

**Logs:**

```text
Embedding label grounding: enabled, top_k=8, strategy=kg_first
KB candidate ranking debug: label=... pre_top5=[...] post_top5=[...]   # default on; --no-debug-kg-selection to disable
```

### `llm_first` (optional)

1. **LLM** reads scene context and the perception label/caption and proposes `action`, `target_object`, `rationale`, and `confidence` **without** being limited to a pre-built candidate list.
2. **KG** maps the LLM target to a catalog label (exact match, fuzzy match, or embedding nearest neighbor within `type + target_culture`).
3. Stage 3 receives a **grounded** label plus `visual_attributes` from the graph.

**When to use:** Infographics, noisy detector labels, or when you want scene-driven choices (e.g. building → landmark, not a random food item from a bad type guess).

Set in `.env`:

```env
REASONING_POLICY_REASONING_STRATEGY=llm_first
```

---

## Object type inference

Before LLM or KB candidate lookup, each object gets a cultural **type** (`FOOD`, `LANDMARK`, `SYMBOL`, `CLOTHING`, `FLAG`, etc.). This drives which slice of the graph is searched.

### Signal resolver (`signal_resolver.py`)

The resolver combines perception signals (label, caption, attributes, quality flags) with the KB type vocabulary and policy weights — without per-image hardcoded maps in Python.

- Builds an `ObjectEditContext` with inferred type, allowed target types, and substitution fitness scores.
- Reads **`data/knowledge_base/cultural_mappings.json`** via `KnowledgeLoader` for `label_to_type`, `preferred_substitutions`, `substitution_rules`, and `visual_attributes_by_label`.
- Person regions (YOLO person classes or policy `detector_person_labels`) route clothing substitutions via `person_region_target_type` (default `CLOTHING`).

### Priority (highest first)

| Step | Source | Example |
|------|--------|---------|
| 1 | `cultural_mappings.json` → `label_to_type` | `cowboy_hat` → `CLOTHING` |
| 2 | `type_label_cues` in `reasoning.yaml` | `building` in label → `LANDMARK` |
| 3 | KB node on source label | Exact graph match |
| 4 | KB token index (stopword-filtered) | Caption tokens vs graph labels |
| 5 | `semantic_type` fallback | `icon` / `symbol` → `SYMBOL`; `flag` → `FLAG` |

**Important:** Perception labels (e.g. `illustration_japanese_building`) are **never replaced** by grounding hints. Hints only widen KB candidate retrieval.

### Stopwords

Generic tokens (`a`, `and`, `in`, …) are ignored when scoring types and when matching grounding overlap. Without this, many FOOD nodes falsely win because food names share English stopwords with captions.

Config: `policy.type_inference_stopwords` in `reasoning.yaml`.

### Label cues

Keyword → type map for infographic-style detector labels:

```yaml
type_label_cues:
  building: LANDMARK
  ninja: SYMBOL
  sushi: FOOD
  kimono: CLOTHING
```

Extend this file when you add new detector label patterns; no Python change required.

---

## Label grounding (optional hint)

For icons with `detector_caption_mismatch` or `semantic_type: icon|symbol`, the engine may compute a **grounding hint** (KB label) to merge extra candidates. Hints do **not** overwrite the perception `label` used in the edit plan.

Grounding passes:

1. Exact normalized match on label/caption tokens  
2. Token overlap (min `grounding_min_label_token_overlap`, default 1)  
3. Optional embedding rank (min `grounding_min_embedding_token_overlap`, default 2 shared non-stopword tokens)

Disable embedding pass: `use_embedding_label_grounding: false` in policy.

---

## Other Stage-2 features

| Feature | Description |
|---------|-------------|
| **Scene-object NMS** | Overlapping perception boxes deduped before LLM calls (`REASONING_DEDUP_IOU`, default `0.45`) |
| **Parallel LLM** | Per-object reasoning in a thread pool (`REASONING_MAX_WORKERS`, `REASONING_CALL_INTERVAL_S`) |
| **Text rewrite** | OCR regions → `edit_text` with layout-aware length and placeholder skipping (lorem ipsum) |
| **region_replace** | Infographic rows inferred from OCR geometry when object detection is sparse |
| **Avoid lists** | KB + `cultural_mappings.culture_avoid` + CLI `--avoid`; candidates filtered before LLM/grounding |
| **Target diversity** | `used_targets` deprioritizes repeating the same substitute on multiple regions |
| **Strict mode** | CLI `--strict`; enforces KB-grounded targets and minimum transform density |
| **Embedding cache** | KB label embeddings cached on disk for faster repeated grounding |

---

## Configuration

### Policy file

`src/reasoning/config/reasoning.yaml` → `policy:` section.

| Key | Default | Purpose |
|-----|---------|---------|
| `reasoning_strategy` | `kg_first` | `kg_first` or `llm_first` |
| `hybrid_candidate_ranking.enabled` | `true` | Property + embedding hybrid rank for KB candidates |
| `hybrid_candidate_ranking.log_detail` | `true` | INFO logs for pool, filter, and ranked top-N scores |
| `hybrid_candidate_ranking.log_top_n` | `5` | How many ranked candidates to print per object |
| `type_inference_stopwords` | list | Tokens ignored in type/grounding match |
| `type_label_cues` | map | Keyword → `FOOD` / `LANDMARK` / `SYMBOL` / … |
| `grounding_min_label_token_overlap` | 1 | Token pass for grounding hints |
| `grounding_min_embedding_token_overlap` | 2 | Embedding pass overlap requirement |
| `type_inference_min_token_overlap` | 1 | KB token index type scoring |
| `use_embedding_label_grounding` | true | Enable embedding grounding pass |
| `scope_excluded_types` | COUNTRY, CULTURE | Never use as bbox substitution types |
| `fallback_localized_obj_type` | SYMBOL | Fallback when type unknown |
| `semantic_type_fallbacks` | icon→SYMBOL, flag→FLAG, … | Perception semantic_type mapping |
| `substitution_min_fitness` | 0.12 | Minimum fitness to accept a catalog substitute |
| `person_region_target_type` | CLOTHING | Type pool for human/person regions |

### Environment overrides

Prefix: `REASONING_POLICY_` + key in UPPER_SNAKE (see `.env.example`).

```env
REASONING_POLICY_REASONING_STRATEGY=kg_first
REASONING_POLICY_HYBRID_CANDIDATE_RANKING_ENABLED=true
REASONING_POLICY_GROUNDING_MIN_LABEL_TOKEN_OVERLAP=1
REASONING_POLICY_GROUNDING_MIN_EMBEDDING_TOKEN_OVERLAP=2
REASONING_POLICY_TYPE_INFERENCE_MIN_TOKEN_OVERLAP=1
REASONING_MAX_WORKERS=4
REASONING_CALL_INTERVAL_S=0.35
REASONING_DEDUP_IOU=0.45
```

### Cultural mappings file

`data/knowledge_base/cultural_mappings.json` is loaded beside `countries_graph.json`:

- `label_to_type` — noisy detector labels → KB types
- `preferred_substitutions` — exact label + target culture → catalog object
- `substitution_rules` — token + type → ranked targets
- `visual_attributes_by_label` — inpaint hints for Stage 3
- `culture_avoid` — extra avoid strings per culture

Regenerate the graph after editing mappings used at generation time: [knowledge_graph.md](knowledge_graph.md).

### LLM provider

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key
LLM_MODEL=llama-3.3-70b-versatile
```

Stage 2 does not load vision weights; it runs in the same Docker service as Stages 1 and 3 for path and `.env` consistency.

---

## CLI

```bash
python src/reasoning/main.py \
  --input data/output/my_run/json/japan_stage1_perception.json \
  --target India \
  --kg data/knowledge_base/countries_graph.json \
  --output data/output/my_run/json/japan_stage2_reasoning.json
```

Optional: `--avoid item1 item2`, `--output-dir`, `--run-name`.

Full pipeline (recommended):

```bash
docker-compose run --rm pipeline python src/main.py \
  --img /app/data/input/samples/japan.jpg \
  --target India \
  --no-cache \
  --run-name my_run
```

Use `--no-cache` after changing reasoning policy or perception output so Stage 2 is recomputed.

---

## Output JSON

Stage-2 file includes:

- Adapted `objects` / `scene` / `text` (same schema as Stage 1, culturally updated fields)
- `edit_plan.transformations` / `edit_plan.preservations`
- `edit_text` (OCR rewrites)
- Optional `region_replace` for infographic grids

Each transformation retains `original_object` = **perception label** (e.g. `illustration_japanese_building`) and `target_object` = **grounded KB label** (e.g. `Taj Mahal`).

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|----------------|-----|
| Everything becomes `FOOD` / Chapati | Wrong type inference (stopwords or missing label cue) | Add cue in `type_label_cues`; confirm `type_inference_stopwords`; re-run with `--no-cache` |
| LLM target ignored | Grounding failed, fell back to catalog[0] | Check logs for `LLM-first KB grounding`; widen KB or fix type |
| Stale plan after code change | Stage 2 cache | Delete `*_stage2_reasoning.json` or use `--no-cache` |
| `preserve` for all objects | Empty KB pool for type+culture | Regenerate graph; check `obj_type` in logs |
| Stage 3 replaces with wrong visual | Good plan, bad inpaint | See [realization README](../src/realization/README.md) and `realization_config.json` |

---

## Module map

| File | Role |
|------|------|
| `engine.py` | Policy, NMS dedup, parallel LLM loops, LLM-first / KG-first, plan assembly |
| `signal_resolver.py` | Dynamic type inference, substitution fitness, person-region routing |
| `knowledge_loader.py` | Graph load, cultural_mappings, candidates, embeddings, avoid/style/sensitivity |
| `llm_client.py` | Provider calls, JSON parsing, Retry-After handling |
| `policy_config.py` | Load `reasoning.yaml` + env overrides |
| `prompt_config.py` | Prompt templates |
| `config/reasoning.yaml` | Policy + prompts |
| `schemas.py` | Pydantic I/O models |

**Related:** [Knowledge graph](knowledge_graph.md) · [AI architecture](AI.md) · [Quick start](QUICKSTART.md)
