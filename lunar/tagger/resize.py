"""Batch resize a dataset, in place, to training sizes.

Every image is brought into a size window: the short side aimed at a minimum,
the long side held under a maximum, and both sides snapped to a bucket step so
a trainer's aspect buckets take them without a second resize. An image that
has to grow goes through the chosen upscaler; one that has to shrink is a
plain Lanczos resize.

The window is an aim, not a promise. A panorama cannot be 1024 on the short
side and 1536 on the long side at once, and the maximum is the one that wins.
With *fill_max* on there is no window: every long side goes to the maximum.

Nothing is ever stretched. Landing on a bucket means the picture is resized to
*cover* the target and the few pixels left over are trimmed evenly from both
ends of one axis; of the buckets on either side of the image, the one that
trims the least is the one used.

The originals are overwritten: the user keeps their own backup. So an image that
already fits is not written again, which would only cost it quality; each new
image is finished in a temp file before it replaces the old one; and an image
that cannot be replaced safely is reported and left as it was.

:func:`plan_size` is pure arithmetic and :func:`plan` only reads image
headers, so the server can describe a run before the worker is asked for it.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from ..core.log import get_logger
from . import files, imageops
from .files import TaggerPathError  # noqa: F401 - the routes catch it from here

log = get_logger(__name__)

#: the upscaler that needs no model file
LANCZOS = "Lanczos"

#: "keep" writes each image back in the format it has
Format = Literal["keep", "png", "jpg", "webp"]
FORMATS: tuple[str, ...] = ("keep", "png", "jpg", "webp")

#: extensions that already are a format, so converting to it renames nothing
_SAME: dict[str, frozenset[str]] = {
    "png": frozenset({".png"}),
    "jpg": frozenset({".jpg", ".jpeg", ".jfif"}),
    "webp": frozenset({".webp"}),
}

#: how many failures a job reports in detail before it stops collecting them
MAX_REPORTED_ERRORS = 20

#: how many distinct output sizes a plan lists
MAX_SIZES = 40

#: growth smaller than this is rounding, not an upscale worth a model pass
_GROW_SLACK = 1.002


class ResizeSettings(BaseModel):
    """The part of the form a preset carries: everything but the folder."""

    #: the short side is brought up to this where the maximum allows
    min_side: int = Field(default=1024, ge=64, le=8192)
    #: the long side is never larger than this
    max_side: int = Field(default=1536, ge=64, le=8192)
    #: bring every long side up to max_side; min_side then has no say
    fill_max: bool = False
    #: both sides are multiples of this. 1 turns the snapping off.
    bucket: int = Field(default=64, ge=1, le=1024)
    #: what enlarges an image that is too small: "Lanczos" or a model file
    upscaler: str = LANCZOS
    format: Format = "keep"
    #: jpg and webp only
    quality: int = Field(default=95, ge=50, le=100)


class ResizeConfig(ResizeSettings):
    #: the folder that holds the numbered folders, as in Train
    input_dir: str = ""


class PlanBody(BaseModel):
    config: ResizeConfig = Field(default_factory=ResizeConfig)


# ---------------------------------------------------------------------------
# the arithmetic
# ---------------------------------------------------------------------------
class SizePlan(BaseModel):
    """What happens to one image."""

    width: int
    height: int
    #: the size it is resized to before the trim
    cover_width: int
    cover_height: int
    #: left, top, right, bottom inside the cover size
    crop: tuple[int, int, int, int]
    #: the resize factor; above 1 the image grows
    scale: float
    #: the share of the picture the trim removes, 0..1
    trimmed: float

    @property
    def grows(self) -> bool:
        return self.scale > _GROW_SLACK

    @property
    def unchanged(self) -> bool:
        return abs(self.scale - 1.0) < 1e-9 and self.trimmed == 0.0


def _aim(
    width: int, height: int, min_side: int, max_side: int, fill_max: bool = False
) -> float:
    """The scale that brings the image into the window, before any snapping."""
    long_edge = max(width, height)
    short_edge = min(width, height)
    if fill_max or long_edge > max_side:
        return max_side / long_edge
    if short_edge < min_side:
        return min(min_side / short_edge, max_side / long_edge)
    return 1.0


def _steps(value: float, bucket: int, ceiling: int) -> list[int]:
    """The bucket sizes on either side of *value*, inside the ceiling."""
    top = max(bucket, (ceiling // bucket) * bucket)
    below = max(bucket, int(math.floor(value / bucket)) * bucket)
    above = max(bucket, int(math.ceil(value / bucket)) * bucket)
    return sorted({min(below, top), min(above, top)})


def plan_size(
    width: int,
    height: int,
    min_side: int,
    max_side: int,
    bucket: int,
    fill_max: bool = False,
) -> SizePlan:
    """Where a ``width x height`` image lands, and how it gets there."""
    width, height = max(1, int(width)), max(1, int(height))
    min_side = max(1, min(int(min_side), int(max_side)))
    max_side = max(1, int(max_side))
    bucket = max(1, int(bucket))
    aim = _aim(width, height, min_side, max_side, fill_max)

    if bucket == 1:
        out_w = max(1, round(width * aim))
        out_h = max(1, round(height * aim))
        return SizePlan(
            width=out_w,
            height=out_h,
            cover_width=out_w,
            cover_height=out_h,
            crop=(0, 0, out_w, out_h),
            scale=aim,
            trimmed=0.0,
        )

    widths = _steps(width * aim, bucket, max_side)
    heights = _steps(height * aim, bucket, max_side)
    if fill_max:
        # the long side is the top bucket, never the one under it for less trim
        long_edge = max(width, height)
        widths = widths[-1:] if width == long_edge else widths
        heights = heights[-1:] if height == long_edge else heights

    best: tuple[float, float, int, int, float] | None = None
    for out_w in widths:
        for out_h in heights:
            cover = max(out_w / width, out_h / height)
            kept = (out_w * out_h) / (width * cover * height * cover)
            trimmed = max(0.0, 1.0 - kept)
            # least trimmed first; between equals, the one nearest the aim
            key = (round(trimmed, 6), abs(cover - aim))
            if best is None or key < (best[0], best[1]):
                best = (key[0], key[1], out_w, out_h, cover)
    assert best is not None
    _, _, out_w, out_h, cover = best

    cover_w = max(out_w, round(width * cover))
    cover_h = max(out_h, round(height * cover))
    left = (cover_w - out_w) // 2
    top = (cover_h - out_h) // 2
    return SizePlan(
        width=out_w,
        height=out_h,
        cover_width=cover_w,
        cover_height=cover_h,
        crop=(left, top, left + out_w, top + out_h),
        scale=cover,
        trimmed=max(0.0, 1.0 - (out_w * out_h) / (cover_w * cover_h)),
    )


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def output_path(image: Path, fmt: str) -> Path:
    """What *image* is called afterwards: itself, unless its format changes."""
    if fmt == "keep" or image.suffix.lower() in _SAME[fmt]:
        return image
    return image.with_suffix(f".{fmt}")


def _name_key(path: Path) -> str:
    return str(path).lower()


def clashes(images: list[Path], fmt: str) -> set[Path]:
    """Images that would end up sharing one name, "cat.jpg" and "cat.png" both to png."""
    counts = Counter(_name_key(output_path(image, fmt)) for image in images)
    return {image for image in images if counts[_name_key(output_path(image, fmt))] > 1}


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:  # pragma: no cover
        return path.name


# ---------------------------------------------------------------------------
# the dry run
# ---------------------------------------------------------------------------
def plan(config: ResizeConfig) -> dict[str, Any]:
    """What a run would do, from the image headers alone. Writes nothing."""
    root = files.input_dir(config.input_dir)
    images = files.dataset_images(root)
    clashing = clashes(images, config.format)

    sizes: Counter[tuple[int, int]] = Counter()
    grow = shrink = keep = trim = unreadable = under_min = 0
    converted = transparent = animated = 0
    worst = 0.0
    for image_path in images:
        try:
            header = files.header(image_path)
        except Exception:
            unreadable += 1
            continue
        if header.animated:
            animated += 1
            continue
        if image_path in clashing:
            continue
        one = plan_size(
            header.width,
            header.height,
            config.min_side,
            config.max_side,
            config.bucket,
            config.fill_max,
        )
        sizes[(one.width, one.height)] += 1
        renamed = output_path(image_path, config.format) != image_path
        converted += renamed
        if one.unchanged:
            keep += 1
        elif one.grows:
            grow += 1
        else:
            shrink += 1
        if header.transparent and (renamed or not one.unchanged):
            transparent += 1
        if one.trimmed > 0:
            trim += 1
            worst = max(worst, one.trimmed)
        if not config.fill_max and min(one.width, one.height) < min(
            config.min_side, config.max_side
        ):
            under_min += 1

    ordered = sorted(sizes.items(), key=lambda item: (-item[1], -item[0][0] * item[0][1]))
    return {
        "count": len(images),
        "upscaled": grow,
        "downscaled": shrink,
        "unchanged": keep,
        "converted": converted,
        "transparent": transparent,
        "animated": animated,
        "clashing": len(clashing),
        "trimmed": trim,
        "worst_trim": round(worst, 4),
        "under_min": under_min,
        "unreadable": unreadable,
        "sizes": [
            {"width": width, "height": height, "count": count}
            for (width, height), count in ordered[:MAX_SIZES]
        ],
        "more_sizes": max(0, len(ordered) - MAX_SIZES),
        "input_dir": str(root),
    }


# ---------------------------------------------------------------------------
# pixels
# ---------------------------------------------------------------------------
def _open(path: Path):
    """One image, upright, as RGB, and its colour profile if that still applies.

    Transparency is laid over white.
    """
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        if getattr(opened, "is_animated", False):
            raise ValueError("animated, left alone")
        opened.load()
        icc = opened.info.get("icc_profile") if opened.mode in ("RGB", "RGBA", "P") else None
        image = ImageOps.exif_transpose(opened) or opened
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            image = image.convert("RGBA")
            backing = Image.new("RGB", image.size, (255, 255, 255))
            backing.paste(image, mask=image.getchannel("A"))
            return backing, icc
        return image.convert("RGB"), icc


def resize_image(image, one: SizePlan, upscale: Callable | None = None):
    """Bring *image* to the planned size. *upscale* is only asked to enlarge."""
    from PIL import Image

    size = (one.cover_width, one.cover_height)
    if image.size != size:
        if one.grows and upscale is not None:
            image = upscale(image, size[0], size[1])
        if image.size != size:
            image = image.resize(size, Image.LANCZOS)
    if one.crop != (0, 0, size[0], size[1]):
        image = image.crop(one.crop)
    return image


def _version(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _replace(image, source: Path, target: Path, quality: int, icc: bytes | None) -> None:
    """Put *image* where *source* is, under *target*'s name."""
    extra: dict[str, Any] = {}
    suffix = target.suffix.lower()
    if suffix in _SAME["jpg"]:
        extra = {"quality": quality, "subsampling": 0}
    elif suffix in _SAME["webp"]:
        extra = {"quality": quality, "method": 4}
    if target != source and target.exists():
        raise FileExistsError(f"{target.name} is already there")
    imageops.save(image, target, icc, extra)
    if target != source:
        try:
            source.unlink()
        except OSError:
            target.unlink()  # one image, not two of it
            raise


# ---------------------------------------------------------------------------
# the job
# ---------------------------------------------------------------------------
def run(
    config: ResizeConfig,
    emit: Callable[[dict], None] | None = None,
    interrupt: Any = None,
    job_id: str = "resize_batch",
    upscale: Callable | None = None,
) -> dict[str, Any]:
    """Resize a dataset in place, one image at a time.

    *upscale* takes ``(image, width, height)`` and returns the enlarged image;
    without one an image that has to grow is resized with Lanczos.
    """
    started = time.time()
    root = files.input_dir(config.input_dir)
    images = files.dataset_images(root)
    clashing = clashes(images, config.format)
    total = len(images)

    def say(event: dict) -> None:
        if emit is not None:
            emit(event)

    say({"type": "job_start", "job_id": job_id, "steps": total})

    written = skipped = failed = upscaled = 0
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

        try:
            target = output_path(image_path, config.format)
            if image_path in clashing:
                raise FileExistsError(f"another image would also become {target.name}")
            version = _version(image_path)
            header = files.header(image_path)
            if header.animated:
                raise ValueError("animated, left alone")
            one = plan_size(
                header.width,
                header.height,
                config.min_side,
                config.max_side,
                config.bucket,
                config.fill_max,
            )
            if one.unchanged and target == image_path:
                skipped += 1
                continue
            image, icc = _open(image_path)
            if image.size != (header.width, header.height):
                one = plan_size(
                    *image.size,
                    config.min_side,
                    config.max_side,
                    config.bucket,
                    config.fill_max,
                )
            result = resize_image(image, one, upscale)
            if _version(image_path) != version:
                raise OSError("it changed while it was being resized")
            if not written:
                # Undoing an older edit would now bring back the wrong size.
                imageops.clear_undo(root)
            _replace(result, image_path, target, config.quality, icc)
            files.drop_latents([target])
            written += 1
            if one.grows:
                upscaled += 1
        except Exception as exc:
            failed += 1
            log.warning("resize failed on %s: %s", name, exc)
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
        "upscaled": upscaled,
        "errors": errors,
        "input_dir": str(root),
        "elapsed": elapsed,
    }
    log.info(
        "resize %s: %s written, %s skipped, %s failed of %s in %.1fs",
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
