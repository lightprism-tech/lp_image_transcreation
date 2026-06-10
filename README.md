<div align="center">

#  Image Transcreation Pipeline

### A Structured Pipeline for Context-Aware Image Transcreation
*Explicit Reasoning, Cultural Grounding, and Controlled Visual Realization*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](https://www.docker.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

**Developed by [LightPrism.tech]**

[Quick Start](#quick-start) • [Features](#features) • [Examples](#examples) • [Documentation](#documentation) • [Contributing](#contributing)

</div>

---

## Overview

Image transcreation adapts visual content for different cultural contexts while preserving semantic intent and layout. The pipeline runs in three explicit stages with JSON handoff between each:

1. **Perception** — detect objects, text, flags, and scene context
2. **Reasoning** — propose culturally grounded substitutions and text rewrites (LLM + knowledge graph)
3. **Realization** — mask-based inpainting, text rendering, and quality gates

The repo includes a pre-built knowledge base (`countries_graph.json`, `cultural_mappings.json`). Clone, configure `.env`, and run — no graph rebuild required for normal use.

---

## Features

- **Three-stage pipeline** with a unified CLI (`src/main.py`) and per-stage entry points
- **Hybrid reasoning** — default `llm_first`: LLM proposes substitutes; KB grounds to catalog labels and supplies `visual_attributes` ([docs/REASONING.md](docs/REASONING.md))
- **Knowledge graph** — countries, culture scopes, and typed concepts for substitution and avoidance ([docs/knowledge_graph.md](docs/knowledge_graph.md))
- **Flag transcreation** — CLIP flag detection in Stage 1; KB-driven `flag_substitution` in Stage 2 ([docs/FLAG_TRANSCREATION.md](docs/FLAG_TRANSCREATION.md))
- **Edit-region refinement** — SAM/GrabCut bbox tightening; placement and size metadata for localized inpaint
- **Infographic support** — icon semantics, OCR-driven `region_replace`, photo-like vs infographic mode
- **Text rewrite** — OCR-region translation with layout and style-family constraints
- **Visual realization** — Azure gpt-image / FLUX / diffusers inpaint; optional LLM prompt refinement; artifact and text quality gates
- **Parallel execution** — concurrent LLM reasoning and non-overlapping inpaint batches
- **Batch runner** — `scripts/run_dataset_batch.py` for dataset evaluation via Docker Compose

---

## Quick Start

Copy `.env.example` to `.env` and set LLM/API keys (Stage 2 requires them). The bundled knowledge graph is used by default.

### Docker (recommended)

```bash
cp .env.example .env          # Windows: copy .env.example .env
docker-compose build
docker-compose run --rm pipeline python src/main.py \
  --img /app/data/input/samples/your_image.jpg \
  --target India
```

Outputs land under `data/output/<run-name>/` on the host. Model caches persist under `./cache` (see [Installation](#installation)).

Realization-only from a prior Stage-2 JSON:

```bash
docker-compose run --rm pipeline python src/main.py \
  --stage2-json /app/data/output/my_run/json/your_image_stage2_reasoning.json
```

### Local

```bash
python -m venv venv
# Windows: venv\Scripts\activate   |   Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
pip install -e .
python src/main.py --img data/input/samples/your_image.jpg --target India
```

Use `--no-cache` after changing policy, knowledge-base files, or code. **Full guide:** [docs/QUICKSTART.md](docs/QUICKSTART.md)

---

## Examples

Sample runs adapt source imagery to **India** (`--target India`). Stage 2 proposes culturally grounded substitutes; Stage 3 applies mask-based inpainting.

<p align="center">
  <strong>Landmark (monument)</strong> — Statue of Liberty → Tirupati Balaji idol
</p>
<p align="center">
  <img src="assets/examples/readme/statue_of_liberty_source_readme.jpg" alt="Source: Statue of Liberty" width="420" />
  &nbsp;&nbsp;
  <img src="assets/examples/readme/statue_of_liberty_stage3_realized_readme.jpg" alt="Transcreated for India (Stage 3)" width="420" />
</p>
<p align="center"><sub>Left: source · Right: Stage 3 output (committed under <code>assets/</code>; pipeline writes to gitignored <code>data/output/</code>)</sub></p>

```bash
python src/main.py \
  --img data/input/samples/statue_of_liberty.jpg \
  --target India \
  --output-dir data/output/image-transcreation-outputs \
  --run-name my_run
```

<p align="center">
  <strong>Lifestyle (school scene)</strong> — clothing and scene grounded to India catalog
</p>
<p align="center">
  <img src="assets/examples/readme/School_source_readme.jpg" alt="Source: school locker scene" width="420" />
  &nbsp;&nbsp;
  <img src="assets/examples/readme/School_stage3_realized_readme.jpg" alt="Transcreated for India (Stage 3)" width="420" />
</p>
<p align="center"><sub>Left: source · Right: Stage 3 output</sub></p>

```bash
python src/main.py \
  --img data/input/samples/DataSet/Lifestyle/School.png \
  --target India \
  --output-dir data/output/image-transcreation-outputs \
  --run-name School
```

---

## Architecture

```mermaid
graph LR
    A[Input Image] --> B[Stage 1: Perception]
    B --> C[Stage 2: Reasoning]
    C --> D[Stage 3: Realization]
    G[Knowledge Base] --> C
```

| Stage | Purpose | Entry point |
|-------|---------|-------------|
| **1. Perception** | Scene structure, OCR, flags, infographic semantics | `python -m perception` |
| **2. Reasoning** | Cultural plan, text rewrite, edit regions | `src/reasoning/main.py` |
| **3. Realization** | Inpaint, text rendering, quality gates | `src/realization/main.py` or `src/main.py` |

**Technical details:** [docs/AI.md](docs/AI.md) · **Reasoning:** [docs/REASONING.md](docs/REASONING.md) · **Realization:** [src/realization/README.md](src/realization/README.md)

---

## Installation

### Prerequisites

- Python 3.8+ or Docker
- 8 GB+ RAM, 10 GB disk space

### Docker

Docker Compose loads `.env` from the project root.

```bash
cp .env.example .env   # Windows: copy .env.example .env
docker-compose build
```

**Model cache:** Compose mounts `./cache` to `/app/cache`. Hugging Face, PyTorch Hub, PaddleOCR, Ultralytics, and related downloads persist across runs. Weights (YOLO, SAM, etc.) stay under `./models` (`MODELS_DIR`). Do not point `HOME` or `HF_HOME` in `.env` to `/root` paths inside the container.

Optional build-time preloading (increases image size):

```bash
PRELOAD_BLIP_MODEL=1
PRELOAD_VIT_DETECTOR=1
docker-compose build pipeline
```

### Local

```bash
git clone <repository-url>
cd image-transcreation-pipeline
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

---

## Usage

### Full pipeline

Required: `--img` and `--target`. Defaults: `--kg data/knowledge_base/countries_graph.json`, `--output-dir data/output`, `--run-name my_run`.

```bash
python src/main.py --img data/input/samples/your_image.jpg --target India
```

See [Common Commands](#common-commands) for stage-by-stage, Docker, batch, and flag examples.

### Stage 1 only

```bash
python -m perception data/input/samples/statue_of_liberty.jpg
python -m perception data/input/samples/DataSet/Lifestyle/School.png --output data/output/json/result.json
```

### Python API (Stage 1)

```python
import logging
from perception.main import main

logger = logging.getLogger(__name__)
result = main("image.jpg")
logger.info("Objects: %s", len(result["objects"]))
```

**Full API reference:** [src/perception/README.md](src/perception/README.md)

---

## Common Commands

| Action | Command |
|--------|---------|
| **Full pipeline** | `python src/main.py --img data/input/samples/statue_of_liberty.jpg --target India` |
| **Flag example** | `python src/main.py --img data/input/samples/DataSet/other/flag.png --target India --run-name flag --no-cache` |
| **Realization-only** | `python src/main.py --stage2-json data/output/my_run/json/statue_of_liberty_stage2_reasoning.json` |
| **Reasoning (Stage 2)** | `python src/reasoning/main.py --input data/output/my_run/json/statue_of_liberty_stage1_perception.json --target India --kg data/knowledge_base/countries_graph.json --image data/input/samples/statue_of_liberty.jpg --output data/output/my_run/json/statue_of_liberty_stage2_reasoning.json` |
| **Realization (Stage 3)** | `python -m src.realization.main --img data/input/samples/statue_of_liberty.jpg --plan data/output/my_run/json/statue_of_liberty_stage2_reasoning.json --output data/output/final_india.png` |
| **Docker: full pipeline** | `docker-compose run --rm pipeline python src/main.py --img /app/data/input/samples/statue_of_liberty.jpg --target India` |
| **Regenerate knowledge graph** | `python scripts/knowledge_graph/generator.py` |
| **Batch dataset** | `python scripts/run_dataset_batch.py --target India` |
| **Tests** | `pytest` or `pytest tests/unit/` |

---

## Output Format

| Artifact | Description |
|----------|-------------|
| `*_stage1_perception.json` | Stage-1 scene graph |
| `*_stage2_reasoning.json` | Adapted plan: `edit_plan`, optional `edit_text`, `region_replace` |
| `*_stage3_realized.png` | Final image |

Stage-2 `edit_plan` includes `replace` / `preserve` actions. `transformations[]` may carry `bbox`, `placement`, and `size` when edit-region refinement ran. Stage 3 prefers `edit_region.bbox` on each object.

Debug images (when enabled) write to `data/output/<run-name>/debug/`. Metrics: `--metrics-output`.

---

## Configuration

Copy `.env.example` to `.env`. Minimum for Stage 2:

```env
LLM_PROVIDER=groq
LLM_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.3-70b-versatile
REASONING_POLICY_REASONING_STRATEGY=llm_first
```

(`GROQ_API_KEY` is also accepted as an alias for `LLM_API_KEY`.)

| Variable | Description | Default |
|----------|-------------|---------|
| `REASONING_POLICY_REASONING_STRATEGY` | `llm_first` or `kg_first` | `llm_first` |
| `REASONING_MAX_WORKERS` | Parallel LLM object-reasoning threads | `4` |
| `REASONING_CALL_INTERVAL_S` | Min seconds between LLM calls | `0.35` |
| `REASONING_DEDUP_IOU` | Stage-2 object NMS dedup threshold | `0.45` |
| `REALIZATION_MAX_WORKERS` | Parallel inpaint workers per batch | `4` |
| `MODELS_DIR` | Model weights (YOLO, SAM, …) | `./models` |
| `CACHE_DIR` | Application cache | `./cache` |

**Reasoning policy:** [docs/REASONING.md](docs/REASONING.md#configuration) · Source: `src/reasoning/config/reasoning.yaml`

**Realization tuning:** `data/config/realization_config.json` (over `src/realization/config/defaults.yaml`; env prefix `REALIZATION_`)

**Perception options:** [src/perception/config/settings.yaml](src/perception/config/settings.yaml)


## Project Structure

```
image-transcreation-pipeline/
├── src/
│   ├── main.py                  # Full pipeline CLI
│   ├── perception/              # Stage 1
│   ├── reasoning/               # Stage 2 (engine, flag_reasoning, edit_region_refiner, …)
│   └── realization/             # Stage 3 (engine, inpaint, prompt_builder, …)
├── data/
│   ├── config/                  # realization_config.json
│   ├── input/                   # Input images
│   ├── knowledge_base/          # countries_graph.json, cultural_mappings.json
│   └── output/                  # Run outputs (json/, images/, debug/)
├── scripts/
│   ├── run_dataset_batch.py
│   └── knowledge_graph/           # KG generator
├── models/                      # Model weights (auto-downloaded)
├── cache/                       # Hub and OCR caches
├── tests/
└── docs/
```

---

## Development

```bash
pytest                              # All tests
pytest tests/unit/                  # Unit tests
black src/ tests/                   # Format
flake8 src/ tests/                  # Lint
```

---

## Deployment

Production Docker example (adjust memory/CPU and volume paths for your host):

```bash
docker build -t image-transcreation-pipeline:latest .
docker run --rm --env-file .env --memory="16g" --cpus="4.0" \
  -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models -v $(pwd)/cache:/app/cache \
  -w /app image-transcreation-pipeline:latest \
  python src/main.py --img /app/data/input/samples/your_image.jpg --target India
```

On Windows PowerShell, use `${PWD}` instead of `$(pwd)`.

**Full deployment guide:** [docs/QUICKSTART.md#deployment](docs/QUICKSTART.md)

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, coding standards, and pull request process.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit and push
4. Open a Pull Request

---

## Documentation

- **[Quick Start](docs/QUICKSTART.md)** — Setup and first run
- **[Reasoning (Stage 2)](docs/REASONING.md)** — LLM-first vs KG-first, configuration
- **[Flag transcreation](docs/FLAG_TRANSCREATION.md)** — KB-driven flag substitution
- **[Knowledge graph](docs/knowledge_graph.md)** — Graph structure and regeneration
- **[AI Research](docs/AI.md)** — Technical foundation
- **[Perception](src/perception/README.md)** · **[Reasoning](src/reasoning/README.md)** · **[Realization](src/realization/README.md)** — Stage modules
- **[Examples](assets/examples/)** — Before/after screenshots
- **[Hybrid KG design](docs/HYBRID_KG_IMPLEMENTATION.md)** — Three-layer graph architecture (design reference)
- **[Model cost and quality](docs/MODEL_WORKFLOW_COST_QUALITY.md)** — Operating modes and cost tradeoffs
- **[Improvements backlog](docs/IMPROVEMENTS.md)** — Planned enhancements
- **[Future scope](docs/FUTURE_SCOPE.md)** — Verification loop, API, and extensions

---

## References

1. **Khanuja et al.** (2024). *Image Transcreation for Cultural Relevance.* arXiv:2404.01247v3
2. **Radford et al.** (2021). *CLIP: Learning Transferable Visual Models.* ICML
3. **Li et al.** (2023). *BLIP-2: Bootstrapping Language-Image Pre-training.* NeurIPS

**Full references:** [docs/AI.md#references](docs/AI.md#references)

---

## License

MIT License — See [LICENSE](LICENSE). "LightPrism" and "LightPrism.tech" are trademarks of LightPrism.tech.

---

## Acknowledgments

Ultralytics (YOLOv8) · Salesforce (BLIP) · OpenAI (CLIP) · PaddlePaddle (PaddleOCR) · Stability AI (Stable Diffusion)
