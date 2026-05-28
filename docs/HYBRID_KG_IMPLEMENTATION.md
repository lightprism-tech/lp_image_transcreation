# Hybrid Knowledge Graph Implementation Guide

This document is the implementable design for cultural image transcreation: three layers, data models, scoring, when to persist mappings, and how the pipeline uses them end to end.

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
| **1. Base graph** | What exists in each culture | `scripts/knowledge_graph/countries.json`, `concept_properties.json`, `transcreation_supplement.json` → `data/knowledge_base/countries_graph.json` / `.jsonl` |
| **2. Inference** | Dynamic candidate discovery and ranking | `src/reasoning/knowledge_loader.py`, `src/reasoning/engine.py`, `src/reasoning/signal_resolver.py`, `src/reasoning/config/reasoning.yaml` |
| **3. Approved mappings** | Durable, governable decisions | `data/knowledge_base/cultural_mappings.json` (`approved_mappings`, `preferred_substitutions`, `substitution_rules`, …) |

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

**In this repo:** `KnowledgeLoader.get_candidates_by_scope_traversal(obj_type, target_culture)` plus type-aware pools from `get_candidates_from_kb()` / `get_transcreation_candidates()`.

#### Step 2.2 — Hard filters

For object-level food transcreation with `street_food_ad` and preserve `handheld`, `individual`, `casual`:

| Constraint | Effect |
|------------|--------|
| `category` = Food | Drop non-food |
| `contexts` includes `street_food` or `casual_meal` | Drop home-only items |
| `format` = Handheld (preferred) | Drop flatbread-only components |
| `meal_role` standalone / standalone snack | Drop `MealComponent`, `FullPlateMeal` |

**In this repo:** `KnowledgeLoader.filter_candidates_by_properties()` (enabled via `hybrid_candidate_ranking.property_hard_filter_enabled` in `reasoning.yaml`).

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

**In this repo:** `score_candidate_properties()` + `rank_candidates_hybrid()` (property scores merged with `rank_candidates_by_embedding()`).

### Embeddings in the inference layer

Embeddings **rank** candidates after traversal narrows the pool; they do not replace graph structure or safety rules.

Example embedding text:

- **Burger:** handheld fast-food standalone meal, bun and filling, casual and youth advertising.
- **Vada Pav:** Indian handheld street food, pav with filling, Maharashtra, casual youth contexts.

High semantic similarity supports ranking; low property match (e.g. Chapati) should still lose after hard filters.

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

**In this repo:** `cultural_mappings.json` → `approved_mappings`; resolved by `KnowledgeLoader.find_approved_mapping()` and `CulturalReasoningEngine._resolve_approved_mapping_transform()` before hybrid candidate ranking.

---

## Candidate vs approved (core distinction)

```mermaid
stateDiagram-v2
  [*] --> Candidate: Traversal + scoring
  Candidate --> Approved: Human / business / repeat promotion
  Candidate --> Rejected: Safety or weak fit
  Approved --> Applied: auto_apply true + context match
  Candidate --> Applied: High score + low risk (inferred)
  Candidate --> Review: High risk or sensitive domain
```

| | Candidate | Approved mapping |
|---|-----------|------------------|
| **Origin** | Runtime inference | Stored record |
| **Trust** | Suggestion | Allowed transformation |
| **Status** | `"candidate"` / inferred | `"approved"`, `review_status` |
| **Example** | Burger → Kathi Roll @ 0.78 | Burger → Vada Pav @ 0.91, `auto_apply: true` |

---

## Hybrid query logic

Check approved mappings **first**, then fall back to traversal + scoring.

```python
def transcreate_element(source_element, target_country, scene_context):
    approved = find_approved_mapping(
        source_element, target_country, scene_context
    )
    if approved and approved.get("auto_apply"):
        return approved

    candidates = traverse_target_culture_graph(
        target_country, category=source_element.category
    )
    filtered = filter_candidates(
        candidates, source_element, scene_context, hard_constraints=True
    )
    scored = score_candidates(
        source_element, filtered, scene_context
    )
    safe = apply_safety_rules(scored)

    if not safe:
        return fallback_or_human_review()
    if safe[0].risk_level == "high":
        return human_review_required(safe[0], safe_alternative=safe[1])
  if safe[0].score >= threshold:
        return inferred_mapping(safe[0])
    return fallback_or_human_review()
```

**Implemented path in `engine.py` (kg_first):**

1. Resolve object type and scene context (`signal_resolver.py`).
2. `_resolve_approved_mapping_transform()` if `approved_mapping.enabled`.
3. Else `_collect_kb_candidate_pool()` → scope traversal + KB candidates.
4. `filter_candidates_by_properties()` → `rank_candidates_hybrid()`.
5. LLM picks from ranked list (or `llm_first` reverses LLM-then-ground order).

### Conceptual Cypher: candidate traversal

```cypher
MATCH (india:Country {name: "India"})-[:HAS_STATE|HAS_CITY|HAS_FOOD*]->(c:CulturalElement)
WHERE c.category = "Food"
  AND c.format IN ["Handheld", "Portable"]
  AND c.meal_role IN ["StandaloneMeal", "StandaloneSnackMeal"]
  AND "street_food" IN c.contexts
RETURN c.name, c.format, c.meal_role, c.contexts
```

Scoring runs outside the graph (or via graph analytics); this repo implements it in Python.

### Conceptual Cypher: approved mapping lookup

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
  GEN --> VAL[Post-generation KG validation]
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
      "operation": "replace",
      "risk": "low",
      "mapping_source": "approved_mapping",
      "reason": "Traditional clothing equivalent for Indian festive context"
    },
    {
      "source": "Paper Lantern",
      "target": "Diya",
      "operation": "replace",
      "risk": "low",
      "mapping_source": "approved_mapping"
    },
    {
      "source": "Sakura",
      "target": "Marigold garlands",
      "operation": "replace",
      "risk": "low",
      "mapping_source": "inferred"
    },
    {
      "source": "Torii Gate",
      "target": "Decorated Indian courtyard or festival arch",
      "operation": "replace",
      "risk": "medium",
      "mapping_source": "inferred",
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

**Post-generation validation**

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

Repeated successful inferred mappings (e.g. Sakura → Marigold in festival context) can be **promoted** into `approved_mappings` after review.

---

## Transformation object shapes (pipeline output)

**Approved mapping applied**

```json
{
  "source_element": "Burger",
  "target_element": "Vada Pav",
  "operation": "replace",
  "mapping_source": "approved_mapping",
  "confidence": 0.91,
  "preserve": ["handheld composition", "casual food focus"],
  "change": ["ingredients", "local packaging"],
  "avoid": ["full thali", "religious symbols"]
}
```

**High-scoring inferred (no durable record yet)**

```json
{
  "source_element": "Burger",
  "target_element": "Kathi Roll",
  "operation": "suggest",
  "mapping_source": "inferred",
  "confidence": 0.78,
  "requires_review": false
}
```

**Sensitive — hold for review**

```json
{
  "source_element": "Torii Gate",
  "target_element": "Temple Gate",
  "operation": "hold",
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
| Property hard filter | `KnowledgeLoader.filter_candidates_by_properties()` |
| Property scoring | `KnowledgeLoader.score_candidate_properties()` |
| Hybrid rank | `KnowledgeLoader.rank_candidates_hybrid()` |
| Approved lookup | `KnowledgeLoader.find_approved_mapping()` |
| Engine orchestration | `CulturalReasoningEngine._collect_kb_candidate_pool()`, `_resolve_approved_mapping_transform()` |
| Policy weights | `src/reasoning/config/reasoning.yaml` → `hybrid_candidate_ranking.weights` |
| Type / context signals | `src/reasoning/signal_resolver.py` |

### Configuration (no hardcoded weights in code)

```yaml
# src/reasoning/config/reasoning.yaml (excerpt)
hybrid_candidate_ranking:
  enabled: true
  property_hard_filter_enabled: true
  weights:
    category_match: 0.20
    context_match: 0.25
    format_match: 0.20
    visual_similarity: 0.15
    cultural_relevance: 0.10
    embedding_similarity: 0.10
approved_mapping:
  enabled: true
  require_review_for_high_risk: true
```

Override via `.env` using `REASONING_POLICY_*` prefixes (see `policy_config.py`).

### Regenerate graph after property or mapping updates

```bash
python scripts/knowledge_graph/generator.py
```

Merges `concept_properties.json` onto nodes and embeds mapping metadata from `cultural_mappings.json`.

### Long-term embedding storage (recommended)

| Artifact | Role |
|----------|------|
| `countries_graph.json` | Structure + `embedding_views_text` (human-readable passages) |
| `countries_graph_embeddings.npz` | Float vectors (semantic / visual / functional), keyed by node `id` |
| `countries_graph_embeddings.meta.json` | Model, dimension, counts |
| `embedding_profiles.json` | Curated profiles (also under `data/knowledge_base/` after regen) |

Default: vectors are **not** stored in JSON (`KG_EMBEDDINGS_INLINE_JSON=0`). The reasoning loader reads the sidecar automatically.

**Docker:** mount `data/` and ship both JSON + `.npz` under `data/knowledge_base/`. Compose sets `KG_EMBEDDINGS_INLINE_JSON=0` and mounts `scripts/knowledge_graph` for profiles.

### Related docs

- Stage 2 runtime behavior: [REASONING.md](./REASONING.md)
- Model and cost tradeoffs: [MODEL_WORKFLOW_COST_QUALITY.md](./MODEL_WORKFLOW_COST_QUALITY.md)

---

## Rollout and operations

| Step | Status |
|------|--------|
| Baseline KG + cultural_mappings sidecar | Done |
| Scope traversal candidate path | Done |
| Property scoring + configurable weighting | Done |
| `approved_mappings` + `find_approved_mapping` | Done |
| High-risk review gating (`auto_apply`, `safe_alternative`) | Done |
| Offline evaluation set (consistency, cultural fit, safety) | Pending |
| Promote repeated high-performing inferred mappings | Operational process |

**Promotion workflow (recommended):**

1. Log hybrid rankings and chosen transforms per run (`hybrid_candidate_ranking.log_detail`).
2. Identify stable top-1 inferred pairs across similar scene contexts.
3. Human review for sensitivity.
4. Append to `approved_mappings` with `valid_contexts`, prompt/negative instructions.
5. Regenerate graph if node-level metadata changed.

---

## Validation loop (post-generation)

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

Closes the loop: failed or warned validations inform new `negative_instruction` fields and new approved records.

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
