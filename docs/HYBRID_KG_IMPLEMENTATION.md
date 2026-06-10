# Hybrid Knowledge Graph Implementation Guide

**Design reference** for the three-layer cultural KG (base graph, inference/ranking, approved mappings). For day-to-day operation, start with [knowledge_graph.md](knowledge_graph.md) and [REASONING.md](REASONING.md).

This document covers data models, scoring, when to persist mappings, and end-to-end pipeline behavior in depth.

**Implementation status:** Layers 1–3 are live as JSON graph + Python inference (not Neo4j). Hybrid candidate ranking, approved mappings, and multi-view embeddings are implemented. Score-threshold auto-apply, inferred `requires_review` flags, post-generation KG validation, and full hard-filter coverage remain design targets — see [Rollout and operations](#rollout-and-operations).

**Default reasoning strategy:** `llm_first` (LLM proposes, KB grounds). `kg_first` is optional — see [Reasoning strategies](#reasoning-strategies).

## Core principle

**Do not manually create direct mapping edges for everything.**

Use graph structure, properties, and embeddings to discover target-culture candidates. Create explicit mapping records only for important, approved, repeated, risky, or business-critical transformations.

| Approach | Strength | Weakness |
|----------|----------|----------|
| Explicit mappings only | Consistent, governable | Graph explodes (N sources x M targets) |
| Traversal + properties only | Flexible, maintainable | Inconsistent across wording; weak on sensitive domains |
| **Hybrid** | Flexibility + control | Requires clear candidate vs approved distinction |

**One-line summary:** Paths suggest relationships. Properties refine them. Embeddings rank them. Rules remove unsafe options. Explicit mappings store final approved decisions.

---

## High-level architecture

```mermaid
flowchart TB
  subgraph L1["Layer 1: Base Cultural Graph"]
    C1[Country / Region / City scopes]
    E1[Cultural elements with rich properties]
    C1 --> E1
  end

  subgraph L2["Layer 2: Inference and Ranking"]
    T[Traverse target culture graph]
    F[Filter by hard constraints]
    S[Score: properties + embeddings + rules]
    T --> F --> S
  end

  subgraph L3["Layer 3: Approved Mapping Layer"]
    M[Stored mapping records with governance]
  end

  L1 --> L2
  L2 --> L3
  L3 -.->|reuse on next request| L2
```

```text
┌─────────────────────────────────────────────┐
│  1. Base Cultural Graph                     │
│  India → State → City → Cultural Elements   │
│  Elements: type, format, context, risk, ... │
└───────────────────┬─────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────┐
│  2. Inference and Ranking Layer             │
│  Traverse → Filter → Score → Safety gate    │
└───────────────────┬─────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────┐
│  3. Approved Mapping Layer                  │
│  Burger → Vada Pav, Kimono → Saree, ...     │
│  context, confidence, prompt rules, review  │
└─────────────────────────────────────────────┘
```

### Repository mapping

| Layer | Purpose | Artifacts in this repo |
|-------|---------|------------------------|
| **1. Base graph** | What exists in each culture | `scripts/knowledge_graph/countries.json`, `concept_properties.json`, `transcreation_supplement.json`, `embedding_profiles.json`, `kg_config.yaml` → `data/knowledge_base/countries_graph.json` / `.jsonl` + `countries_graph_embeddings.npz` |
| **2. Inference** | Dynamic candidate discovery and ranking | `src/reasoning/knowledge_loader.py`, `engine.py`, `signal_resolver.py`, `compound_label.py`, `embedding_text.py`, `kg_embedding_store.py`, `kg_settings.py`, `policy_config.py`, `config/reasoning.yaml` |
| **3. Approved mappings** | Durable, governable decisions | `data/knowledge_base/cultural_mappings.json` (`approved_mappings`, `preferred_substitutions`, `substitution_rules`, …) |

### Storage model (important)

The hybrid KG is **not** backed by Neo4j or another graph database. At runtime, `KnowledgeLoader` loads flat JSON into in-memory indexes (`_country_type_index`, `_scope_type_index`, `_scope_children`, `_node_to_country`). Cypher examples later in this doc are **conceptual** — they describe the traversal logic, not a live query language.

**Graph topology (schema v3):**

- Nodes: `COUNTRY` (stage 1) → nested `CULTURE` scopes (stage 2, via `PART_OF`) → typed concepts such as `FOOD`, `CLOTHING`, `LANDMARK` (stage 3, via `ASSOCIATED_WITH`).
- Properties: `transcreation_properties` on concept nodes (from `concept_properties.json` at build time).
- Embeddings: multi-view vectors (`semantic`, `visual`, `functional`) in a `.npz` sidecar keyed by node `id`.

See [knowledge_graph.md](./knowledge_graph.md) for schema and regeneration details.

---

## Layer 1: Base Cultural Graph

The base graph stores **cultural structure and element details**, not final cross-culture mapping decisions.

### Scope hierarchy (conceptual)

```mermaid
graph TD
  India[India]
  USA[USA]
  Japan[Japan]

  India --> MH[Maharashtra]
  India --> MP[Madhya Pradesh]
  India --> DL[Delhi]

  MH --> Mumbai[Mumbai]
  Mumbai --> VP[Vada Pav]

  MP --> Bhopal[Bhopal]
  Bhopal --> Chapati[Chapati]

  DL --> CB[Chole Bhature]

  USA --> Burger[Burger]

  Japan --> Kimono[Kimono]
  Japan --> Lantern[Paper Lantern]
  Japan --> Torii[Torii Gate]
```

At this stage there is **no** `Burger --maps_to--> Vada Pav` edge. Both Vada Pav and Chapati are under India and both are food, but their **roles differ** (standalone handheld snack vs meal component). That difference lives in properties.

### CulturalElement node (logical model)

Properties are attached via `concept_properties.json` and merged at graph generation time (`scripts/knowledge_graph/generator.py`).

**Burger (USA, handheld fast food)**

```json
{
  "id": "food_burger",
  "type": "CulturalElement",
  "name": "Burger",
  "country": "USA",
  "category": "Food",
  "properties": {
    "sub_category": "FastFood",
    "format": "Handheld",
    "meal_role": "StandaloneMeal",
    "serving_style": "Individual",
    "contexts": ["casual_meal", "fast_food", "youth_ad", "street_food"],
    "visual_features": ["bun", "filling", "layered", "round", "handheld"],
    "sensitivity_level": "low"
  }
}
```

**Vada Pav (India, street handheld)**

```json
{
  "id": "food_vada_pav",
  "type": "CulturalElement",
  "name": "Vada Pav",
  "country": "India",
  "region": "Maharashtra",
  "category": "Food",
  "properties": {
    "sub_category": "StreetFood",
    "format": "Handheld",
    "meal_role": "StandaloneSnackMeal",
    "serving_style": "Individual",
    "contexts": ["street_food", "casual_meal", "youth_ad"],
    "visual_features": ["pav", "filling", "round", "handheld"],
    "sensitivity_level": "low"
  }
}
```

**Chapati (India, meal component — poor object-level substitute for burger)**

```json
{
  "id": "food_chapati",
  "type": "CulturalElement",
  "name": "Chapati",
  "country": "India",
  "category": "Food",
  "properties": {
    "sub_category": "Flatbread",
    "format": "Flatbread",
    "meal_role": "MealComponent",
    "serving_style": "SharedOrPlateBased",
    "contexts": ["home_meal", "daily_food", "family_meal"],
    "visual_features": ["round", "flat", "bread"],
    "sensitivity_level": "low"
  }
}
```

In the generated graph, nodes use `transcreation_properties` on catalog items. The reasoning layer reads them via `KnowledgeLoader.get_transcreation_properties()` and `infer_source_properties()`.

---

## Layer 2: Inference and Ranking

### Question answered

Given a source element and target culture, **what are the best candidate replacements?**

### Example input

```json
{
  "source_element": "Burger",
  "source_country": "USA",
  "target_country": "India",
  "scene_context": "street_food_ad",
  "mapping_level": "object",
  "preserve": ["handheld", "casual", "single-person food"]
}
```

### Pipeline steps

```mermaid
flowchart LR
  A[Source element + target culture] --> B[Traverse target graph]
  B --> C[Collect typed candidates]
  C --> D[Hard property filters]
  D --> E[Weighted scoring]
  E --> F[Safety / policy gates]
  F --> G[Ranked candidates or review]
```

#### Step 2.1 — Traverse target culture graph

Collect food-related nodes under India (states, cities, scoped associations):

| Candidate | Notes |
|-----------|--------|
| Vada Pav | Strong street-food handheld |
| Aloo Tikki Burger | Brand-localization style |
| Kathi Roll | Handheld wrap |
| Samosa | Snack, weaker visual match |
| Pav Bhaji | Plate/street, weaker object-level |
| Chapati | Filtered: meal component |
| Thali | Filtered: full plate meal |
| Dosa, Idli, Biryani | Different meal roles |

**In this repo:** Candidate pool assembly in `CulturalReasoningEngine._collect_kb_candidate_pool()`:

1. `get_transcreation_candidates()` — token rules from `substitution_rules`.
2. `get_candidates_by_scope_traversal(obj_type, target_culture)` — BFS from target country through nested culture scopes.
3. Fallback: `get_nodes_by_type_and_culture()` when traversal returns nothing.
4. Boost: `get_preferred_substitution()` moves a preferred label to the front when present.

Type filtering happens upstream via `signal_resolver.filter_candidates_for_context()`; the pool is already scoped to the inferred object type.

#### Step 2.2 — Hard filters vs soft scoring

**Design intent** (full constraint set):

| Constraint | Intended effect |
|------------|-----------------|
| `category` = Food | Drop non-food |
| `contexts` includes `street_food` or `casual_meal` | Drop home-only items |
| `format` = Handheld (preferred) | Drop flatbread-only components |
| `meal_role` standalone / standalone snack | Drop `MealComponent`, `FullPlateMeal` |

**As implemented today:** `KnowledgeLoader.filter_candidates_by_properties()` applies **hard drops only for meal-role mismatches**:

- Source has a standalone meal role → drop candidates with `MealComponent` or `FullPlateMeal`.
- Source is handheld → drop handheld flatbread components (`format=Flatbread` + component role) when `block_handheld_flatbread_component` is true.

`category`, `contexts`, and `format` are **soft scores** in `score_candidate_properties()`, not hard filters. Toggle hard filtering via `hybrid_candidate_ranking.property_hard_filter_enabled` in `reasoning.yaml` (or `REASONING_POLICY_HYBRID_CANDIDATE_RANKING_PROPERTY_HARD_FILTER_ENABLED`).

Meal-role lists and flatbread blocking are configured in both `kg_config.yaml` (build snapshot) and `reasoning.yaml` → `hybrid_candidate_ranking.meal_role_filter`.

#### Step 2.3 — Score candidates

**Final score (config-driven weights in `reasoning.yaml`):**

```text
Final Score =
  category_match_score        × 0.20
+ context_match_score         × 0.25
+ format_match_score          × 0.20
+ visual_similarity_score     × 0.15
+ cultural_relevance_score    × 0.10
+ embedding_similarity_score  × 0.10
```

**Burger → India (illustrative ranking)**

| Candidate | Context | Format | Visual | Cultural | Typical use |
|-----------|---------|--------|--------|----------|-------------|
| Aloo Tikki Burger | Very high | Very high | Very high | Medium | Brand / product localization |
| Vada Pav | Very high | Very high | High | Very high | Street-food transcreation |
| Kathi Roll | High | High | Medium | High | Good alternative |
| Samosa | High | Medium | Low | High | Medium |
| Pav Bhaji | High | Low | Low | High | Weak object-level |
| Chapati / Thali | Low | Low | Low–Med | High | Weak for object-level |

**In this repo:** `score_candidate_properties()` + `rank_candidates_hybrid()` (property subscores merged with embedding rank score from `rank_candidates_by_embedding()`).

**Multi-view embedding blend** (within the embedding subscore):

```text
Embedding score =
  semantic_view_similarity  × 0.45
+ visual_view_similarity    × 0.35
+ functional_view_similarity × 0.20
```

View weights come from `hybrid_candidate_ranking.embedding_view_weights` in `reasoning.yaml` (defaults mirror `kg_config.yaml` → `embeddings.view_weights`). View text is synthesized at build time (`embedding_text.py`, `embedding_profiles.json`) and stored as `embedding_views_text` on nodes; runtime can rebuild query views via `build_query_embedding_views()`.

### Embeddings in the inference layer

Embeddings **rank** candidates after traversal narrows the pool; they do not replace graph structure or safety rules.

Example embedding text (semantic view):

- **Burger:** handheld fast-food standalone meal, bun and filling, casual and youth advertising.
- **Vada Pav:** Indian handheld street food, pav with filling, Maharashtra, casual youth contexts.

High semantic similarity supports ranking; low property match (e.g. Chapati) should still lose after hard filters and soft-score weighting.

**Storage:** Precomputed vectors live in `countries_graph_embeddings.npz` (loaded by `kg_embedding_store.py`). Default: vectors are **not** inlined in JSON (`KG_EMBEDDINGS_INLINE_JSON=0`). If `sentence-transformers` is unavailable at runtime, embedding rank degrades gracefully and property scores still apply.

---

## Layer 3: Approved Mapping Layer

Approved records are **not** a flood of graph edges. Each record is a governed transformation decision.

### Example: Burger → Vada Pav

```json
{
  "id": "map_burger_to_vada_pav_india_street_food",
  "source_element": "Burger",
  "target_element": "Vada Pav",
  "source_country": "USA",
  "target_country": "India",
  "mapping_level": "object",
  "mapping_type": "functional_visual_equivalent",
  "valid_contexts": ["street_food_ad", "casual_food_ad", "youth_campaign"],
  "invalid_contexts": ["fine_dining", "religious_event", "formal_family_dinner"],
  "confidence": 0.91,
  "risk_level": "low",
  "review_status": "approved",
  "auto_apply": true,
  "reason": "Both are handheld, casual, single-person street-food style items with bread and filling.",
  "preserve_features": ["handheld", "casual", "single-person portion", "food focus"],
  "change_features": ["ingredients", "packaging", "local food identity"],
  "prompt_instruction": "Replace the burger with a vada pav while preserving the handheld fast-food composition.",
  "negative_instruction": "Do not convert the item into a full thali or home meal unless the scene-level context changes."
}
```

### Sensitive mapping example: Torii Gate

Traversal may rank **Temple Gate** highly (both religious architecture). Governance overrides auto-apply:

```json
{
  "source_element": "Torii Gate",
  "target_element": "Temple Gate",
  "target_country": "India",
  "mapping_type": "religious_architecture_equivalent",
  "risk_level": "high",
  "review_status": "requires_human_review",
  "auto_apply": false
}
```

Safer approved alternative:

```json
{
  "source_element": "Torii Gate",
  "target_element": "Decorative Festival Arch",
  "target_country": "India",
  "mapping_type": "safe_visual_context_equivalent",
  "risk_level": "medium",
  "review_status": "approved",
  "auto_apply": true,
  "valid_contexts": ["festival_ad", "non_religious_scene"]
}
```

**In this repo:** `cultural_mappings.json` → `approved_mappings`; resolved by `KnowledgeLoader.find_approved_mapping()` (via `compound_label.pick_best_approved_mapping()` for noisy compound labels) and `CulturalReasoningEngine._resolve_approved_mapping_transform()` **before** hybrid candidate ranking.

**High-risk governance (implemented on approved records):**

- `auto_apply: false` → mapping is skipped unless a `safe_alternative` is defined; when risk is high or `review_status` is `requires_human_review`, the safe alternative is used instead.
- Inferred candidates from hybrid ranking do **not** currently emit `requires_review` or `operation: hold` — the LLM makes the final pick (see Hybrid query logic below).

---

## Candidate vs approved (core distinction)

```mermaid
stateDiagram-v2
  [*] --> Candidate: Traversal + scoring
  Candidate --> Approved: Human / business / repeat promotion
  Candidate --> Rejected: Avoid list or LLM preserve
  Approved --> Applied: auto_apply true + context match
  Candidate --> Applied: LLM picks top-ranked candidate
  Candidate --> Review: Planned — not auto-flagged today
```

| | Candidate | Approved mapping |
|---|-----------|------------------|
| **Origin** | Runtime inference + LLM selection | Stored record |
| **Trust** | Suggestion | Allowed transformation |
| **Status** | Ranked pool (not persisted) | `"approved"`, `review_status` |
| **Example** | Burger → Kathi Roll (top-3 ranked) | Burger → Vada Pav @ 0.91, `auto_apply: true` |

---

## Hybrid query logic

Check approved mappings **first**, then fall back to traversal + scoring, then **LLM final decision**.

```python
def transcreate_element(source_element, target_country, scene_context):
    approved = find_approved_mapping(
        source_element, target_country, scene_context
    )
    if approved and approved.get("auto_apply"):
        return approved  # mapping_source: approved_mapping

    candidates = collect_kb_candidate_pool(
        source_element, target_country, scene_context
    )
    # rules + scope_traversal + preferred_substitution
    filtered = filter_candidates_by_properties(candidates, source_properties)
    filtered = filter_by_avoid_list(filtered, culture_avoid)
    ranked = rank_candidates_hybrid(source_element, filtered, scene_context)

    # kg_first: LLM must pick from ranked list or preserve
    return llm_object_reasoning(source_element, ranked, scene_context)
```

**Design-only branches (not automated today):** score-threshold auto-apply for inferred mappings, `requires_review` flags on high-risk inferred candidates, and `approved_mapping.require_review_for_high_risk` (defined in YAML but not read by engine code).

### Reasoning strategies

Controlled by `policy.reasoning_strategy` in `reasoning.yaml` (override: `REASONING_POLICY_REASONING_STRATEGY`).

| Strategy | Order | When to use |
|----------|-------|-------------|
| **`llm_first`** (default) | Approved → LLM proposes target → KB grounds to catalog | Scene-driven choices; default in `reasoning.yaml` |
| **`kg_first`** | Approved → KB pool + hybrid rank → LLM picks from list | Catalog-safe; LLM constrained to ranked shortlist |

**Implemented path in `engine.py` (`kg_first`):**

1. Resolve object type and scene context (`signal_resolver.resolve_object_edit_context()`).
2. `_resolve_approved_mapping_transform()` when `approved_mapping.enabled`.
3. Else `_collect_kb_candidate_pool()`:
   - `get_transcreation_candidates()` + scope traversal (or type index fallback)
   - preferred substitution boost
   - `infer_source_properties()` → `filter_candidates_by_properties()` → avoid list
   - `rank_candidates_hybrid()`
4. LLM `object_reasoning` prompt picks from ranked candidates (or preserve).
5. Output `Transformation` with `visual_attributes` for Stage 3.

**`llm_first` path:** Steps 1–2 identical; then LLM decides without a pre-built list; KB grounds the free-text target to a catalog node.

### Conceptual Cypher (not used at runtime)

The repo uses in-memory JSON traversal. The queries below illustrate equivalent logic if the graph were stored in a property graph database.

**Candidate traversal:**

```cypher
MATCH (india:Country {name: "India"})-[:HAS_STATE|HAS_CITY|HAS_FOOD*]->(c:CulturalElement)
WHERE c.category = "Food"
  AND c.format IN ["Handheld", "Portable"]
  AND c.meal_role IN ["StandaloneMeal", "StandaloneSnackMeal"]
  AND "street_food" IN c.contexts
RETURN c.name, c.format, c.meal_role, c.contexts
```

Scoring runs outside the graph; this repo implements it in Python (`score_candidate_properties`, `rank_candidates_hybrid`).

**Approved mapping lookup:**

```cypher
MATCH (source:CulturalElement {name: "Burger"})-[:HAS_APPROVED_MAPPING]->(m:CulturalMapping)-[:TARGET_ELEMENT]->(target:CulturalElement)
WHERE m.target_country = "India"
  AND "street_food_ad" IN m.valid_contexts
  AND m.auto_apply = true
RETURN target.name, m.prompt_instruction, m.negative_instruction, m.confidence
ORDER BY m.confidence DESC
LIMIT 1
```

Equivalent: `find_approved_mapping("Burger", "India", scene_context="street_food_ad")`.

---

## End-to-end image transcreation flow

**Repository examples** (full pipeline, `--target India`, before/after images): [README.md#examples](../README.md#examples) (`statue_of_liberty.jpg`, `DataSet/Lifestyle/School.png`).

```mermaid
flowchart TB
  IMG[Source image] --> VISION[Stage 1: Vision detection]
  VISION --> LINK[Entity linking to source KG nodes]
  LINK --> CHECK{Approved mapping?}
  CHECK -->|yes, auto_apply| USE[Use mapping rule]
  CHECK -->|no| TRAV[Traverse target KG]
  TRAV --> FILT[Filter by properties]
  FILT --> RANK[Rank: properties + embeddings]
  RANK --> SAFE[Safety check]
  USE --> PLAN[Transformation plan]
  SAFE --> PLAN
  PLAN --> PROMPT[Prompt builder]
  PROMPT --> GEN[Stage 3: Image generation]
  GEN --> VAL[Post-generation CLIP validation]
```

### Worked example: Japanese festival → India family marketing

**Input**

```json
{
  "source_image": "Japanese street festival image",
  "target_country": "India",
  "target_region": "North India",
  "use_case": "family festival marketing image"
}
```

**Stage 1 — Detections (illustrative)**

```json
{
  "elements": [
    {"name": "Kimono", "category": "Clothing", "role": "main_character_clothing"},
    {"name": "Paper Lantern", "category": "Decoration", "role": "lighting"},
    {"name": "Torii Gate", "category": "Architecture", "role": "background"},
    {"name": "Sakura", "category": "Flower", "role": "decoration"}
  ],
  "mood": ["festive", "warm", "family-friendly"]
}
```

**Per-element hybrid resolution**

| Source | Traverse / rank | Approved? | Decision |
|--------|-----------------|-----------|----------|
| Kimono | Saree, Lehenga, Kurta | Kimono → Saree | Use approved or top rank |
| Paper Lantern | Diya, string lights, marigold | Paper Lantern → Diya | Use approved |
| Sakura | Marigold garlands, rangoli | — | Inferred festive floral |
| Torii Gate | Temple gate, festival arch | High risk on temple gate | Prefer festival arch / courtyard; review if temple |

**Transformation plan (structured)**

```json
{
  "transformations": [
    {
      "source": "Kimono",
      "target": "Saree",
      "action": "transform",
      "risk": "low",
      "mapping_source": "approved_mapping",
      "reason": "Traditional clothing equivalent for Indian festive context"
    },
    {
      "source": "Paper Lantern",
      "target": "Diya",
      "action": "transform",
      "risk": "low",
      "mapping_source": "approved_mapping"
    },
    {
      "source": "Sakura",
      "target": "Marigold garlands",
      "action": "transform",
      "risk": "low"
    },
    {
      "source": "Torii Gate",
      "target": "Decorated Indian courtyard or festival arch",
      "action": "transform",
      "risk": "medium",
      "requires_review": false,
      "safe_alternative": "Decorative Festival Arch"
    }
  ],
  "avoid": [
    "Do not add deity images",
    "Do not add random sacred symbols",
    "Do not keep Japanese script",
    "Do not over-stereotype Indian setting"
  ]
}
```

**Prompt fragment (from KG + mappings)**

Transform the Japanese festival scene into an Indian festive family scene. Replace kimono-style clothing with sarees and kurtas. Replace paper lanterns with diyas and warm string lights. Replace sakura with marigold garlands. Replace the torii background with a decorated courtyard or neutral festival arch, not a religious temple unless explicitly required. Preserve warm lighting, family-friendly mood, and composition. Remove Japanese text. Avoid deity images and stereotypical exaggeration.

**Post-generation validation (today vs planned)**

**Implemented:** Stage 3 runs composite CLIP validation (`realization/engine.py` → `passes_composite_validation()`) — cultural, object-presence, and grounding scores against configurable thresholds. This is **not** a KG re-check loop.

**Planned (design target):**

```json
{
  "status": "pass_with_warning",
  "checks": [
    "Japanese clothing removed",
    "Indian festive clothing present",
    "Lanterns replaced",
    "No torii gate",
    "No unexpected sacred symbols"
  ],
  "warnings": [
    {"issue": "Small Japanese sign still visible", "action": "regenerate or edit text area"}
  ]
}
```

Repeated successful inferred mappings (e.g. Sakura → Marigold in festival context) can be **promoted** into `approved_mappings` after review (manual process today).

---

## Transformation object shapes (pipeline output)

Stage 2 emits standard `Transformation` entries in the edit plan. Shapes below show **design intent**; fields in *italics* reflect what the engine actually sets today.

**Approved mapping applied** *(engine sets `mapping_source`, `mapping_id`, `visual_attributes`)*

```json
{
  "source_element": "Burger",
  "target_element": "Vada Pav",
  "action": "transform",
  "mapping_source": "approved_mapping",
  "mapping_id": "map_burger_to_vada_pav_india_street_food",
  "confidence": 0.91,
  "rationale": "Both are handheld, casual, single-person street-food style items...",
  "visual_attributes": {"shape": "...", "color_template": "..."}
}
```

**LLM-chosen from hybrid-ranked pool** *(no `mapping_source` field today)*

```json
{
  "source_element": "Burger",
  "target_element": "Kathi Roll",
  "action": "transform",
  "confidence": 0.78,
  "rationale": "Handheld street-food fit for casual ad context",
  "visual_attributes": {"shape": "...", "color_template": "..."}
}
```

**Sensitive — design target for inferred high-risk** *(not auto-emitted; approved path uses `safe_alternative` instead)*

```json
{
  "source_element": "Torii Gate",
  "target_element": "Temple Gate",
  "action": "hold",
  "mapping_source": "inferred",
  "risk_level": "high",
  "requires_review": true,
  "safe_alternative": "Decorative Festival Arch"
}
```

---

## Data model reference

### A. CulturalElement (base graph)

Stored as graph nodes with `transcreation_properties` (see Layer 1 examples).

### B. Inferred candidate (usually not persisted)

```json
{
  "source_element": "Burger",
  "candidate": "Vada Pav",
  "target_country": "India",
  "inference_score": 0.89,
  "matched_properties": ["food", "handheld", "casual", "street_food"],
  "status": "candidate"
}
```

### C. Approved mapping (persisted)

See Layer 3 examples; live entries in `data/knowledge_base/cultural_mappings.json` under `approved_mappings`.

Legacy sections still used alongside hybrid flow:

- `preferred_substitutions` — quick deterministic preferences
- `substitution_rules` — token / pattern rules
- `label_to_type` — perception label → cultural type
- `visual_attributes_by_label` — Stage 3 visual hints
- `culture_avoid` — forbidden elements per culture

---

## When to create explicit mappings

Create an approved mapping when **any** of the following is true:

| Trigger | Example |
|---------|---------|
| **A. Repeated use** | Kimono → Saree, Paper Lantern → Diya |
| **B. Human approval** | Torii Gate → Festival Arch after review |
| **C. Sensitive domain** | Religion, ethnicity, sacred objects, gender, politics, stereotypes |
| **D. Business-critical** | Burger → Aloo Tikki Burger (brand rule), not Vada Pav |
| **E. Prompt-specific** | Preserve warm glow; negative: no deity images |
| **F. Validation-specific** | Must remove Japanese text; kimono must not remain |

### When not to store

- Weak or exploratory similarity only
- Obvious low-value pairs (e.g. Chapati ↔ Burger “both are food”)
- Rarely reused pairs safely inferred each time
- Properties and traversal already yield stable results

---

## Why hybrid beats alternatives

### vs explicit-only mappings

For 1000 elements and 20 target cultures, full pairwise mappings explode. Hybrid stores **only what matters**; the rest is inferred.

### vs traversal-only

Slight prompt changes can reorder ranks (Vada Pav vs Aloo Tikki Burger). Production needs **consistency** and **human gates** on sensitive mappings — explicit records provide that.

```mermaid
graph LR
  subgraph ExplicitOnly["Explicit only"]
    E1[Huge edge set]
    E2[Hard to maintain]
  end
  subgraph TraverseOnly["Traversal only"]
    T1[Flexible]
    T2[Inconsistent / risky]
  end
  subgraph Hybrid["Hybrid"]
    H1[Graph discovers]
    H2[Mappings govern]
  end
```

---

## Integration in this repository

### Implemented APIs

| Capability | Module / symbol |
|------------|-----------------|
| Scope traversal | `KnowledgeLoader.get_candidates_by_scope_traversal()` |
| Type index fallback | `KnowledgeLoader.get_nodes_by_type_and_culture()` |
| Token rule candidates | `KnowledgeLoader.get_transcreation_candidates()` |
| Property hard filter (meal role) | `KnowledgeLoader.filter_candidates_by_properties()` |
| Property scoring | `KnowledgeLoader.score_candidate_properties()` |
| Embedding rank (multi-view) | `KnowledgeLoader.rank_candidates_by_embedding()` |
| Hybrid rank | `KnowledgeLoader.rank_candidates_hybrid()` |
| Source property inference | `KnowledgeLoader.infer_source_properties()` |
| Approved lookup | `KnowledgeLoader.find_approved_mapping()` → `compound_label.pick_best_approved_mapping()` |
| Engine orchestration | `CulturalReasoningEngine._collect_kb_candidate_pool()`, `_resolve_approved_mapping_transform()`, `_run_kg_first_object_reasoning()` |
| Sidecar I/O | `kg_embedding_store.export_embedding_sidecar()` / load in `KnowledgeLoader._load_embedding_sidecar()` |
| View text synthesis | `embedding_text.synthesize_embedding_views()` |
| Config resolution | `kg_settings.py` (graph snapshot), `policy_config.py` (runtime overrides) |
| Type / context signals | `signal_resolver.resolve_object_edit_context()`, `filter_candidates_for_context()` |
| Artifact verification | `scripts/knowledge_graph/verify_kg_artifacts.py` |

### Configuration hierarchy (no hardcoded weights in code)

1. **`scripts/knowledge_graph/kg_config.yaml`** — build-time defaults; copied into graph JSON `knowledge` / `embeddings` blocks on regen.
2. **`src/reasoning/config/reasoning.yaml`** — runtime policy; overrides graph defaults for ranking, strategy, and prompts.
3. **`.env`** — `REASONING_POLICY_*` merges over `reasoning.yaml`; `KG_*` controls graph generation.

```yaml
# src/reasoning/config/reasoning.yaml (excerpt)
policy:
  reasoning_strategy: llm_first
  hybrid_candidate_ranking:
    enabled: true
    property_hard_filter_enabled: true
    log_detail: true
    weights:
      category_match: 0.20
      context_match: 0.25
      format_match: 0.20
      visual_similarity: 0.15
      cultural_relevance: 0.10
      embedding_similarity: 0.10
    embedding_view_weights:
      semantic: 0.45
      visual: 0.35
      functional: 0.20
    meal_role_filter:
      standalone_roles: [standalonemeal, standalonesnackmeal]
      component_roles: [mealcomponent, fullplatemeal]
      block_handheld_flatbread_component: true
  approved_mapping:
    enabled: true
    require_review_for_high_risk: true  # YAML only — not wired in engine yet
```

**Common env overrides** (see `.env.example`):

| Variable | Purpose |
|----------|---------|
| `REASONING_POLICY_REASONING_STRATEGY` | `llm_first` (default) or `kg_first` |
| `REASONING_POLICY_HYBRID_CANDIDATE_RANKING_ENABLED` | Toggle hybrid ranking |
| `REASONING_POLICY_HYBRID_CANDIDATE_RANKING_PROPERTY_HARD_FILTER_ENABLED` | Meal-role hard filter |
| `REASONING_POLICY_HYBRID_CANDIDATE_RANKING_WEIGHTS_*` | e.g. `CATEGORY_MATCH=0.20` |
| `REASONING_POLICY_APPROVED_MAPPING_ENABLED` | Toggle approved lookup |
| `KG_EMBEDDING_MODEL` | Default `all-MiniLM-L6-v2` |
| `KG_SKIP_EMBEDDINGS` | `1` for fast rebuild without vectors |
| `KG_EMBEDDINGS_INLINE_JSON` | `0` = sidecar only (default) |
| `KG_MAX_ATTRS_PER_CULTURE` | Edge cap per culture (default 75) |

Nested keys use double underscores: `REASONING_POLICY_HYBRID_CANDIDATE_RANKING_EMBEDDING_VIEW_WEIGHTS_SEMANTIC=0.45`.

### Regenerate graph after property or mapping updates

```bash
python scripts/knowledge_graph/generator.py
python scripts/knowledge_graph/verify_kg_artifacts.py   # optional sanity check
```

Merges `concept_properties.json` onto nodes, applies `embedding_profiles.json`, computes multi-view vectors, and writes the `.npz` sidecar. Runtime **also** loads standalone `cultural_mappings.json` from the same directory as the graph (sidecar wins for rules, avoid lists, and visual attributes).

### Embedding artifacts

| Artifact | Role |
|----------|------|
| `countries_graph.json` | Structure + `embedding_views_text` + `knowledge` config snapshot |
| `countries_graph_embeddings.npz` | Float vectors (semantic / visual / functional), keyed by node `id` |
| `countries_graph_embeddings.meta.json` | Model, dimension, counts |
| `embedding_profiles.json` | Curated profiles under `scripts/knowledge_graph/` (source) |

Default: vectors are **not** stored in JSON (`KG_EMBEDDINGS_INLINE_JSON=0`). The reasoning loader reads the sidecar automatically.

**Docker:** mount `data/` and ship both JSON + `.npz` under `data/knowledge_base/`. Compose sets `KG_EMBEDDINGS_INLINE_JSON=0` and mounts `./scripts` read-only (includes `knowledge_graph/` profiles).

### Tests

| Test file | Coverage |
|-----------|----------|
| `tests/unit/test_reasoning_engine.py` | Approved mapping, filter, hybrid rank |
| `tests/unit/test_reasoning_knowledge_loader.py` | Loader traversal, scoring |
| `tests/unit/test_compound_label_kg.py` | Compound label approved-mapping disambiguation |
| `tests/unit/test_kg_generator.py` | Generator + supplement |
| `tests/unit/test_kg_sidecar_load.py` | Sidecar load integration |
| `tests/unit/test_kg_embedding_store.py` | Sidecar export/load |

### Related docs

- Graph schema and generation: [knowledge_graph.md](./knowledge_graph.md)
- Stage 2 runtime behavior: [REASONING.md](./REASONING.md)
- Model and cost tradeoffs: [MODEL_WORKFLOW_COST_QUALITY.md](./MODEL_WORKFLOW_COST_QUALITY.md)

---

## Rollout and operations

| Step | Status |
|------|--------|
| Baseline KG + `cultural_mappings.json` sidecar | Done |
| Multi-view embeddings + `.npz` sidecar | Done |
| Scope traversal + type index fallback | Done |
| Property scoring + configurable hybrid weighting | Done |
| Meal-role hard filter (flatbread component block) | Done |
| Full category/context/format hard filters | Not implemented (soft scores only) |
| `approved_mappings` + `find_approved_mapping` + compound labels | Done |
| High-risk gating on approved records (`auto_apply`, `safe_alternative`) | Done |
| `kg_first` / `llm_first` strategies | Done |
| Inferred mapping metadata (`mapping_source: inferred`, `requires_review`) | Not implemented |
| Score-threshold auto-apply without LLM | Not implemented |
| `require_review_for_high_risk` config enforcement | YAML only |
| Post-generation KG validation loop | Not implemented (CLIP validation only) |
| Offline evaluation set (consistency, cultural fit, safety) | Pending |
| Promote repeated high-performing inferred mappings | Manual / operational |

**Promotion workflow (recommended):**

1. Enable ranking logs (`hybrid_candidate_ranking.log_detail: true` — default on).
2. Identify stable top-1 inferred pairs across similar scene contexts from run logs.
3. Human review for sensitivity.
4. Append to `approved_mappings` in `cultural_mappings.json` with `valid_contexts`, `prompt_instruction`, `negative_instruction`.
5. Regenerate graph if node-level metadata changed (`generator.py`).

---

## Validation loop (post-generation)

**Today:** Composite CLIP scores in Stage 3 (`passes_composite_validation()`). No vision re-check against KG rules.

**Planned loop:**

```mermaid
sequenceDiagram
  participant S3 as Stage 3 output
  participant V as Vision re-check
  participant KG as KG rules
  participant FB as Feedback store

  S3->>V: Re-detect elements
  V->>KG: Expected replacements present?
  KG->>KG: Forbidden artifacts absent?
  KG->>FB: pass / warn / fail + actions
  FB-->>KG: Promote to approved_mappings (manual)
```

When implemented, failed or warned validations would inform new `negative_instruction` fields and new approved records.

---

## Final mental model

```text
Base graph     → what exists in each culture
Traversal      → what target candidates are available
Properties     → which candidates are structurally similar
Embeddings     → which candidates are semantically close
Rules          → which candidates are safe
Explicit maps  → which candidate is approved for transformation
```

**Flexibility from inference + control from explicit mappings** — the right model for cultural image transcreation in this pipeline.
