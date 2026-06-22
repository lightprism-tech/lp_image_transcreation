# Flag transcreation (Stage 2 fast path)

National flags detected by Stage 1 CLIP (`clip_flag_detector`) use a **KB-driven fast path** in Stage 2. They skip per-object LLM reasoning and resolve substitution from `reasoning_knowledge.flag_substitution` in `cultural_mappings.json`.

## Flow

1. **Stage 1** — `FlagDetector` tags objects with `detector_backend: clip_flag_detector` (name from `settings.yaml` → `flag_detector.detector_backend`).
2. **Stage 2** — `src/reasoning/flag_reasoning.py`:
   - In flag-dominant scenes, non-flag body regions may be **preserved** (hand, arm, clothing).
   - CLIP-flag objects call `resolve_flag_substitution()` → `Transformation` without LLM.
3. **Stage 3** — Flag-specific inpaint prompts (`realization.yaml` → `flag_prompt_template`).

## Target flag label (culture-agnostic)

`resolve_target_flag_label()` picks the replacement label in this order:

1. `flag_substitution.target_label_template` (default `{target_culture} Flag`)
2. FLAG nodes in the catalog for `--target`
3. `label_aliases` / `find_node` for the template label
4. Optional `target_label_overrides` in KB (governed per-target overrides only)

Source-country patterns (e.g. US/Japan → India) are **not** hardcoded. Any detected source flag maps to the target culture's flag via the template and catalog.

## Configuration sources

| Concern | Source |
|---------|--------|
| CLIP country prompts | `data/knowledge_base/flag_clip_prompts.json` (generated) |
| Substitution rules | `cultural_mappings.json` → `reasoning_knowledge.flag_substitution` |
| Flag-dominant scene rules | `reasoning_knowledge.scene_relations.flag_dominant` |
| Detector backend name | `reasoning.yaml` → `policy.clip_flag_detector_backend` |
| Inpaint instructions | `realization.yaml` → `prompt_builder.flag_*` |

## Regenerate flag CLIP prompts

```bash
python scripts/knowledge_graph/flag_clip_prompts_builder.py
```

Or run the full graph generator (it invokes the builder at the end).
