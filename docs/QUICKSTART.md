# Quick Start Guide

Get the pipeline running in minutes. Overview and examples: [README.md](../README.md).

## Prerequisites

- Python 3.8+ or Docker
- 8 GB+ RAM, 10 GB disk space (models)

## 1. Configure environment

```bash
cp .env.example .env   # Windows: copy .env.example .env
```

Set LLM keys for Stage 2 (required for full pipeline):

```env
LLM_PROVIDER=groq
LLM_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.3-70b-versatile
REASONING_POLICY_REASONING_STRATEGY=llm_first
```

(`GROQ_API_KEY` is also accepted as an alias for `LLM_API_KEY`.)

The repo includes `data/knowledge_base/countries_graph.json` — no graph rebuild needed for a first run.

## 2. Docker (recommended)

From the repository root:

```bash
docker-compose build
docker-compose run --rm pipeline python src/main.py \
  --img /app/data/input/samples/your_image.jpg \
  --target India
```

Outputs: `data/output/<run-name>/json/` and `images/` on the host.

**Caches:** Compose mounts `./cache` and `./models`. Hugging Face, PyTorch Hub, and PaddleOCR artifacts persist across runs. Do not point `HOME` or `HF_HOME` in `.env` to `/root` paths inside the container.

**Interactive shell:** `docker-compose run --rm pipeline /bin/bash`

## 3. Local install

```bash
python -m venv venv
# Windows: venv\Scripts\activate   |   Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
pip install -e .

python src/main.py --img data/input/samples/your_image.jpg --target India
```

Use `--no-cache` after changing policy, knowledge-base files, or code.

## Documented examples

Before/after images and commands: [README.md#examples](../README.md#examples).

```bash
python src/main.py \
  --img data/input/samples/statue_of_liberty.jpg \
  --target India \
  --output-dir data/output/image-transcreation-outputs \
  --run-name my_run
```

## Run stages individually

| Stage | Command |
|-------|---------|
| **1 — Perception** | `python -m perception data/input/samples/statue_of_liberty.jpg --output data/output/json/result.json` |
| **2 — Reasoning** | `python src/reasoning/main.py --input data/output/my_run/json/statue_of_liberty_stage1_perception.json --target India --kg data/knowledge_base/countries_graph.json --image data/input/samples/statue_of_liberty.jpg --output data/output/my_run/json/statue_of_liberty_stage2_reasoning.json` |
| **3 — Realization** | `python -m src.realization.main --img data/input/samples/statue_of_liberty.jpg --plan data/output/my_run/json/statue_of_liberty_stage2_reasoning.json --output data/output/final.png` |

Pass `--image` to Stage 2 when running standalone so edit-region refinement can load pixels.

Stage guides: [Perception](../src/perception/README.md) · [Reasoning](REASONING.md) · [Realization](../src/realization/README.md)

## Batch dataset

```bash
python scripts/run_dataset_batch.py --dry-run --limit 3
python scripts/run_dataset_batch.py --target India
```

Defaults: `scripts/config/batch_defaults.yaml`. Input folders under `data/input/samples/DataSet/`.

## First run

The first run downloads models (YOLO, BLIP, CLIP, PaddleOCR, SAM) — often several minutes on CPU. Subsequent runs are much faster once `./cache` and `./models` are warm.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Import errors | `pip install -e .` |
| Model download failures | Ensure writable `CACHE_DIR`; in Docker use repo `docker-compose.yml` with `./cache` mounted |
| Out of memory | Lower `image.max_size` in `src/perception/config/settings.yaml` |
| Stale Stage-2 plan | Delete `*_stage2_reasoning.json` or use `--no-cache` |
| Docker build issues | `docker-compose build --no-cache` |

**Performance:** `export OMP_NUM_THREADS=4` · GPU OCR: `OCR_GPU=true`

## Deployment

Production Docker (adjust paths on Windows):

```bash
docker build -t image-transcreation-pipeline:latest .
docker run --rm --env-file .env --memory="16g" --cpus="4.0" \
  -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models -v $(pwd)/cache:/app/cache \
  -w /app image-transcreation-pipeline:latest \
  python src/main.py --img /app/data/input/samples/your_image.jpg --target India
```

Cloud (ECS, Cloud Run, ACI): use the same image with equivalent volume mounts and env file.

## Next steps

- [Reasoning configuration](REASONING.md)
- [Knowledge graph maintenance](knowledge_graph.md)
- [Flag transcreation](FLAG_TRANSCREATION.md)
- [AI research notes](AI.md)
- [Future scope](FUTURE_SCOPE.md)
- [Contributing](../CONTRIBUTING.md)
