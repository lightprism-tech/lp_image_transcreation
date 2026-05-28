# README example images

JPEGs in `readme/` are **committed to git** so the root [README.md](../../README.md) renders on GitHub.

Pipeline outputs under `data/output/` are **gitignored** — after a local run, copy new Stage-3 images here if you want to refresh the README:

| README file | Typical local source |
|-------------|----------------------|
| `readme/statue_of_liberty_source_readme.jpg` | `data/input/samples/statue_of_liberty.jpg` (resize to max width 640) |
| `readme/statue_of_liberty_stage3_realized_readme.jpg` | `data/output/image-transcreation-outputs/my_run/images/statue_of_liberty_stage3_realized.png` |
| `readme/School_source_readme.jpg` | `data/input/samples/DataSet/Lifestyle/School.png` |
| `readme/School_stage3_realized_readme.jpg` | `data/output/image-transcreation-outputs/School/images/School_stage3_realized.png` |

Regenerate previews from repo root (requires Pillow): resize sources and Stage-3 outputs to max width 640 JPEG under `readme/`.
