"""
Run the full transcreation pipeline in Docker for each image under a dataset folder.

Example (from project root):
  python scripts/run_dataset_batch.py
  python scripts/run_dataset_batch.py --dry-run
  python scripts/run_dataset_batch.py --target India --input-dir data/input/samples/DataSet
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import yaml

logger = logging.getLogger(__name__)

_BATCH_DEFAULTS_PATH = Path(__file__).resolve().parent / "config" / "batch_defaults.yaml"


def _load_batch_defaults() -> dict[str, Any]:
    if not _BATCH_DEFAULTS_PATH.is_file():
        logger.warning("Batch defaults config missing: %s", _BATCH_DEFAULTS_PATH)
        return {}
    with open(_BATCH_DEFAULTS_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _parse_extensions(raw: str) -> frozenset[str]:
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    normalized = []
    for part in parts:
        normalized.append(part if part.startswith(".") else f".{part}")
    return frozenset(normalized)


def _discover_images(root: Path, extensions: frozenset[str]) -> List[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {root}")

    images: List[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            images.append(path)
    return images


def _host_to_container_path(image_path: Path, project_root: Path, container_root: str) -> str:
    rel = image_path.resolve().relative_to(project_root.resolve())
    root = container_root.rstrip("/")
    return f"{root}/{rel.as_posix()}"


def _build_pipeline_command(
    *,
    docker_compose: str,
    service: str,
    container_img: str,
    target: str,
    run_name: str,
    no_cache: bool,
    extra_args: Sequence[str],
) -> List[str]:
    cmd: List[str] = [
        docker_compose,
        "run",
        "--rm",
        service,
        "python",
        "src/main.py",
        "--img",
        container_img,
        "--target",
        target,
        "--run-name",
        run_name,
    ]
    if no_cache:
        cmd.append("--no-cache")
    cmd.extend(extra_args)
    return cmd


def _run_command(cmd: Sequence[str], cwd: Path, dry_run: bool) -> int:
    logger.info("Command: %s", " ".join(cmd))
    if dry_run:
        return 0
    result = subprocess.run(cmd, cwd=str(cwd), check=False)
    return int(result.returncode)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    defaults = _load_batch_defaults()
    default_input_dir = str(defaults.get("input_dir") or "data/input/samples/DataSet")
    default_target = str(defaults.get("target_culture") or "")
    default_compose = str(defaults.get("docker_compose") or "docker-compose")
    default_service = str(defaults.get("service") or "pipeline")
    default_extensions = defaults.get("image_extensions") or []
    if not isinstance(default_extensions, list):
        default_extensions = []
    default_ext_csv = ",".join(
        str(ext).lstrip(".") for ext in default_extensions if str(ext).strip()
    )
    default_no_cache = bool(defaults.get("no_cache", True))
    parser = argparse.ArgumentParser(
        description="Run docker-compose pipeline for each image in a dataset folder.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root,
        help="Repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / default_input_dir,
        help=f"Dataset folder on the host (default: {default_input_dir})",
    )
    parser.add_argument(
        "--target",
        default=default_target,
        required=not bool(default_target),
        help=f"Target culture passed to main.py (default: {default_target or 'from batch_defaults.yaml'})",
    )
    parser.add_argument(
        "--docker-compose",
        default=default_compose,
        help=f"docker-compose executable (default: {default_compose})",
    )
    parser.add_argument(
        "--service",
        default=default_service,
        help=f"Compose service name (default: {default_service})",
    )
    parser.add_argument(
        "--extensions",
        default=default_ext_csv,
        help="Comma-separated image extensions (default from batch_defaults.yaml)",
    )
    parser.add_argument(
        "--no-cache",
        action=argparse.BooleanOptionalAction,
        default=default_no_cache,
        help="Pass --no-cache to main.py (default from batch_defaults.yaml)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failing image (default: continue)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N images (0 = no limit)",
    )
    parser.add_argument(
        "extra_main_args",
        nargs="*",
        help="Extra arguments forwarded to src/main.py after --run-name",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = _parse_args(argv)
    batch_defaults = _load_batch_defaults()
    container_root = str(batch_defaults.get("container_app_root") or "/app")
    project_root: Path = args.project_root.resolve()
    input_dir: Path = (
        args.input_dir if args.input_dir.is_absolute() else project_root / args.input_dir
    ).resolve()
    extensions = _parse_extensions(args.extensions)

    try:
        images = _discover_images(input_dir, extensions)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    if args.limit > 0:
        images = images[: args.limit]

    if not images:
        logger.warning("No images found under %s with extensions %s", input_dir, extensions)
        return 0

    logger.info(
        "Found %d image(s) under %s; target=%s; dry_run=%s",
        len(images),
        input_dir,
        args.target,
        args.dry_run,
    )

    failures: List[Path] = []
    for index, image_path in enumerate(images, start=1):
        run_name = image_path.stem
        container_img = _host_to_container_path(image_path, project_root, container_root)
        cmd = _build_pipeline_command(
            docker_compose=args.docker_compose,
            service=args.service,
            container_img=container_img,
            target=args.target,
            run_name=run_name,
            no_cache=args.no_cache,
            extra_args=args.extra_main_args,
        )
        logger.info("[%d/%d] %s -> run-name=%s", index, len(images), image_path.name, run_name)
        exit_code = _run_command(cmd, project_root, args.dry_run)
        if exit_code != 0:
            logger.error("Failed (%s): %s", exit_code, image_path)
            failures.append(image_path)
            if args.stop_on_error:
                break

    if failures:
        logger.error("Completed with %d failure(s).", len(failures))
        return 1

    logger.info("All %d image(s) processed successfully.", len(images))
    return 0


if __name__ == "__main__":
    sys.exit(main())
