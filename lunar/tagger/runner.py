"""The two jobs: one image for the preview, a whole folder for the batch.

Both take the loaded backends from :mod:`lunar.tagger.registry`. The batch
checks the interrupt flag between images -- never inside one -- so a cancel
never leaves a half-written .txt behind.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from ..core.log import get_logger
from . import files, registry, store
from .merge import build_output_text, merge_with_existing
from .schemas import TaggerConfig

log = get_logger(__name__)

#: how many failures a job reports in detail before it stops collecting them
MAX_REPORTED_ERRORS = 20


def preview(
    config: TaggerConfig,
    image,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Tag one image and hand back everything, writing nothing."""
    device = store.resolve_device(config.device)
    result = registry.tag_image(config, image, device, log_fn, with_candidates=True)
    return {
        "tags": [item.as_dict() for item in result.items],
        "caption": result.caption,
        "text": build_output_text(result, config.combine, config.operators),
        # Taggerine only: what a different threshold would keep, counted in
        # the form without another run. None for every other backend.
        "candidates": (
            [item.as_dict() for item in result.candidates]
            if result.candidates is not None
            else None
        ),
    }


def batch(
    config: TaggerConfig,
    emit: Callable[[dict], None] | None = None,
    interrupt: Any = None,
    job_id: str = "tag_batch",
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Tag the dataset, writing one .txt beside each image."""
    from PIL import Image  # noqa: PLC0415 - the server never gets this far

    started = time.time()
    root = files.input_dir(config.input_dir)
    images = files.dataset_images(root)
    total = len(images)

    def say(event: dict) -> None:
        if emit is not None:
            emit(event)

    say({"type": "job_start", "job_id": job_id, "steps": total})

    device = store.resolve_device(config.device)
    written = 0
    skipped = 0
    failed = 0
    errors: list[dict[str, str]] = []
    status = "completed"

    for position, image_path in enumerate(images, start=1):
        if interrupt is not None and interrupt.is_set():
            status = "interrupted"
            break

        name = _relative(image_path, root)
        say(
            {
                "type": "progress",
                "job_id": job_id,
                "step": position,
                "steps": total,
                "progress": position / total if total else 1.0,
                "file": name,
                "written": written,
                "skipped": skipped,
                "failed": failed,
            }
        )

        txt_path = files.caption_path(image_path)
        existing = txt_path.exists()
        if existing and config.existing_txt == "skip":
            skipped += 1
            continue

        try:
            with Image.open(image_path) as opened:
                opened.load()
                image = opened.convert("RGB")
            result = registry.tag_image(config, image, device, log_fn)
            text = build_output_text(result, config.combine, config.operators)
            if existing and config.existing_txt == "merge":
                text = merge_with_existing(
                    files.read_txt(txt_path),
                    text,
                    config.operators,
                    config.merge_position,
                )
            files.write_txt(txt_path, text)
            written += 1
        except Exception as exc:
            failed += 1
            log.warning("tagger failed on %s: %s", name, exc)
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append({"file": name, "error": f"{type(exc).__name__}: {exc}"})

    elapsed = time.time() - started
    result = {
        "status": status,
        "job_id": job_id,
        "total": total,
        "written": written,
        "skipped": skipped,
        "failed": failed,
        "errors": errors,
        "input_dir": str(root),
        "elapsed": elapsed,
    }
    log.info(
        "tagger %s: %s written, %s skipped, %s failed of %s in %.1fs",
        status,
        written,
        skipped,
        failed,
        total,
        elapsed,
    )
    say(
        {
            "type": "job_end",
            "job_id": job_id,
            "status": status,
            "written": written,
            "skipped": skipped,
            "failed": failed,
            "elapsed": round(elapsed, 2),
        }
    )
    return result


def scan(input_dir: str) -> dict[str, Any]:
    """What ``POST /api/tagger/scan`` reports. No worker, no torch."""
    root = files.input_dir(input_dir)
    found = files.train_folder(root)
    images = found.images
    if not images:
        raise files.no_folders_error(root)
    return {
        "count": len(images),
        "with_txt": files.count_existing(images),
        "folders": [{"name": sub.name, "count": len(inside)} for sub, inside in found.subsets],
        "notes": found.notes(),
        "sample": [_relative(image, root) for image in images[:20]],
        "input_dir": str(root),
    }


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:  # pragma: no cover - dataset_images only yields children
        return path.name
