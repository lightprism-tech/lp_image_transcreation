# Stage 3: Visual Realization

Applies Stage-2 edit plans with mask-based inpainting, text rendering, and quality gates.

**Full pipeline:** [README.md](../../README.md) · **Stage 2 input:** [docs/REASONING.md](../../docs/REASONING.md)

## What it does

- **Object replacement** — parallel inpaint for non-overlapping bboxes (`REALIZATION_MAX_WORKERS`); backends: diffusers, FLUX, Azure gpt-image; mock overlay fallback
- **Text replacement** — OCR bbox + style metadata (font, color, weight)
- **Quality gates** — artifact gate (blank/unchanged crops); text gate (occupancy, contrast, retry)
- **Edit regions** — prefers `edit_region.bbox` and optional polygon masks from Stage 2; pre-inpaint bbox validation
- **Flag prompts** — dedicated fabric-only template (`realization.yaml` → `prompt_builder.flag_prompt_template`)
- **Optional LLM prompt refinement** — `use_llm_prompt_refinement` in config improves inpaint prompt text (image still from diffusion model)

## Quick start

```bash
python src/main.py \
  --img data/input/samples/statue_of_liberty.jpg \
  --target India \
  --output-dir data/output/image-transcreation-outputs \
  --run-name my_run
```

Stage 3 only:

```bash
python -m src.realization.main \
  --img data/input/samples/statue_of_liberty.jpg \
  --plan data/output/my_run/json/statue_of_liberty_stage2_reasoning.json \
  --output data/output/final_india.png
```

Docker (paths inside container):

```bash
docker-compose run --rm pipeline python -m src.realization.main \
  --img /app/data/input/samples/statue_of_liberty.jpg \
  --plan /app/data/output/my_run/json/statue_of_liberty_stage2_reasoning.json \
  --output /app/data/output/final_india.png
```

## Plan input

Use Stage-2 JSON with `edit_plan` (`target_culture`, `transformations`, `preservations`) and `objects` carrying bboxes. The module adapts this to internal `EditPlan` automatically.

For best results, ensure transformations include bbox metadata from edit-region refinement.

## Configuration

Load order: `src/realization/config/defaults.yaml` → `data/config/realization_config.json` → `REALIZATION_*` env.

| Area | Keys |
|------|------|
| Artifact gate | `artifact_gate.min_mean_abs_change`, `min_changed_pixel_ratio`, `min_p95_channel_change` |
| Inpaint | `use_inpainting`, `inpaint_model`, `inpaint_mask_pad_pct`, `use_llm_prompt_refinement` |
| Text gate | `quality_gate.text_*` (SSIM/CLIP-local off by default) |
| Parallelism | `REALIZATION_MAX_WORKERS` |

Example:

```env
REALIZATION_INPAINT_MASK_PAD_PCT=0.08
REALIZATION_ARTIFACT_GATE__MIN_MEAN_ABS_CHANGE=6
```

## Enable real inpainting

The bundled `data/config/realization_config.json` ships with `use_inpainting: true` and `inpaint_model: gpt-image-2` (Azure). To switch backends:

1. `pip install diffusers` (for local inpaint) or configure FLUX/Azure endpoints
2. Set in `data/config/realization_config.json`:

```json
{
  "use_inpainting": true,
  "inpaint_model": "FLUX.2-pro",
  "inpaint_steps": 25,
  "use_llm_prompt_refinement": false
}
```

FLUX env: `AZURE_FLUX_EDIT_URL` or `AZURE_FLUX_IMAGE_URL`, plus `AZURE_OPENAI_API_KEY`.

If inpainting is disabled or backends are unavailable, output falls back to mock overlays.

## Why output may be mock-like

- `use_inpainting` disabled or backend unavailable
- Plan has no actionable bbox replacements
- Artifact gate rejected the crop (check logs for `Artifact gate reject`)
- Text quality gate failed after retry

## Key files

| File | Role |
|------|------|
| `engine.py` | Edit execution, parallel batches, text rendering, gates |
| `inpaint.py` | diffusers, FLUX, Azure backends |
| `prompt_builder.py` | Inpaint and flag prompt templates |
| `prompt_refiner.py` | Optional LLM prompt refinement |
| `edit_bbox_validation.py` | Pre-inpaint bbox checks |
| `schema.py` | Stage-2 to Stage-3 plan adaptation |
| `main.py` | CLI |
