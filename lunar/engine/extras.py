"""Extras: upscale one image, with no sampler involved.

This is A1111's "Extras" tab, single-image, and nothing more: take a picture,
make it bigger with one or two upscalers, blend the second over the first, and
write the result next to the generated images. No checkpoint is loaded, no VAE
is touched and no latent exists at any point.

The geometry is the part that goes wrong, so it lives in pure functions at the
top of this file -- :func:`plan_sizes`, :func:`center_crop_box`,
:func:`passes_needed`, :func:`blend_alpha` -- which are PIL-free, torch-free
and tested on their own. Everything below them is the part that needs pixels.

Two resize modes, numbered as the UI numbers them:

* ``0`` **scale by** -- the result is the source multiplied by a factor.
* ``1`` **scale to** -- the result is exactly ``W x H``. With *crop* on the
  image is scaled to cover the box and the overflow is trimmed off the
  middle; with it off the image is scaled to fit and then pulled to the exact
  box, which is what asking for a size and not asking for a crop means.

Model upscalers have a fixed factor (a 4x ESRGAN always makes it four times
bigger), so reaching a larger target means running the model more than once
and then coming back down with Lanczos -- the same loop Forge runs, capped at
the same three passes so a bad ``scale`` cannot turn into an hour of tiling.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..core.log import get_logger

log = get_logger(__name__)

#: resize_mode values, as the UI numbers them
RESIZE_BY = 0
RESIZE_TO = 1

#: Forge's cap on how many times one model upscaler is re-run.
MAX_PASSES = 3


# ---------------------------------------------------------------------------
# the geometry -- no PIL, no torch, no GPU
# ---------------------------------------------------------------------------
def center_crop_box(
    width: int, height: int, target_w: int, target_h: int
) -> tuple[int, int, int, int]:
    """The ``(left, top, right, bottom)`` that takes ``target`` out of the middle.

    Never larger than what it is cutting from: asking for more than there is
    gives the whole thing back rather than a box hanging off the edge.
    """
    target_w = min(int(target_w), int(width))
    target_h = min(int(target_h), int(height))
    left = max(0, (int(width) - target_w) // 2)
    top = max(0, (int(height) - target_h) // 2)
    return (left, top, left + target_w, top + target_h)


def clamp_factor(
    src_w: int, src_h: int, upscaling_resize: float, max_side: int = 0
) -> float:
    """The "scale by" factor, reduced so the longest side fits *max_side*.

    ``0`` means no ceiling. The result is never below 1.0: a picture that is
    already larger than the ceiling is left alone rather than shrunk, which
    is what "upscale, but not past here" means.
    """
    try:
        factor = float(upscaling_resize)
    except (TypeError, ValueError):
        return 1.0
    if math.isnan(factor):
        return 1.0

    limit = int(max_side or 0)
    if limit <= 0:
        return factor

    longest = max(1, int(src_w), int(src_h))
    return max(1.0, min(factor, limit / longest))


def plan_sizes(
    src_w: int,
    src_h: int,
    resize_mode: int = RESIZE_BY,
    upscaling_resize: float = 2.0,
    resize_w: int = 0,
    resize_h: int = 0,
    crop: bool = True,
    max_side: int = 0,
) -> tuple[int, int, tuple[int, int, int, int] | None]:
    """Work out the size to upscale to, and the crop that follows it.

    Returns ``(work_w, work_h, crop_box)``. The upscalers are aimed at the
    work size; ``crop_box`` is ``None`` unless a centre crop is what turns
    that into the size that was asked for.

    *max_side* is a ceiling on the longest side of the result, and only
    applies in "scale by" mode: the factor is reduced until the result fits,
    but never below 1.0, because a ceiling is not a reason to shrink an image
    that is already over it. It is ignored in "scale to" mode, where the user
    named the exact size they wanted.
    """
    src_w, src_h = max(1, int(src_w)), max(1, int(src_h))

    if int(resize_mode) != RESIZE_TO:
        factor = clamp_factor(src_w, src_h, upscaling_resize, max_side)
        return (
            max(1, int(round(src_w * factor))),
            max(1, int(round(src_h * factor))),
            None,
        )

    target_w, target_h = max(1, int(resize_w)), max(1, int(resize_h))
    if not crop:
        # Scale to fit, then take the exact box asked for. Fitting first keeps
        # the model working on the aspect ratio it was handed.
        return target_w, target_h, None

    scale = max(target_w / src_w, target_h / src_h)
    work_w = max(target_w, int(math.ceil(src_w * scale)))
    work_h = max(target_h, int(math.ceil(src_h * scale)))
    return work_w, work_h, center_crop_box(work_w, work_h, target_w, target_h)


def passes_needed(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    model_scale: float,
    limit: int = MAX_PASSES,
) -> int:
    """How many times a fixed-factor model has to run to cover the target.

    Zero when the source is already big enough, and never more than *limit*:
    a 4x model asked for 20x would otherwise tile for a very long time before
    Lanczos threw most of it away.
    """
    scale = float(model_scale)
    if scale <= 1.0:
        return 1 if (src_w < target_w or src_h < target_h) else 0

    width, height = float(max(1, src_w)), float(max(1, src_h))
    passes = 0
    while (width < target_w or height < target_h) and passes < int(limit):
        width *= scale
        height *= scale
        passes += 1
    return passes


def blend_alpha(visibility: float) -> float:
    """The second upscaler's weight, clamped to 0..1."""
    try:
        value = float(visibility)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(value):
        return 0.0
    return min(1.0, max(0.0, value))


def postprocess_lines(
    resize_mode: int,
    upscaling_resize: float,
    target_w: int,
    target_h: int,
    upscaler_1: str,
    upscaler_2: str = "None",
    visibility: float = 0.0,
) -> str:
    """The infotext A1111 appends to an upscaled image, as one line.

    ``Postprocess upscale by: 2, Postprocess upscaler: 4x-UltraSharp``, with
    ``Postprocess upscale to`` in place of ``by`` when a size was asked for
    and the second upscaler named only when it actually contributes.
    """
    parts: list[str] = []
    if int(resize_mode) == RESIZE_TO:
        parts.append(f"Postprocess upscale to: {int(target_w)}x{int(target_h)}")
    else:
        parts.append(f"Postprocess upscale by: {_number(upscaling_resize)}")
    parts.append(f"Postprocess upscaler: {upscaler_1}")

    alpha = blend_alpha(visibility)
    if upscaler_2 and upscaler_2 != "None" and alpha > 0:
        parts.append(f"Postprocess upscaler 2: {upscaler_2}")
        parts.append(f"Postprocess upscaler 2 visibility: {_number(alpha)}")
    return ", ".join(parts)


def _number(value: float) -> str:
    """``2`` rather than ``2.0``; everything else as written."""
    number = float(value)
    return str(int(number)) if number == int(number) else str(round(number, 4))


def append_infotext(source: str, line: str) -> str:
    """Keep whatever the source image carried and add our line under it."""
    text = (source or "").strip()
    if not text:
        return line
    return f"{text}\n{line}"


# ---------------------------------------------------------------------------
# the request
# ---------------------------------------------------------------------------
@dataclass
class ExtrasRequest:
    """One Extras job. Field names are the API's, which are A1111's."""

    job_id: str = "extras"
    image: Any = ""
    resize_mode: int = RESIZE_BY
    upscaling_resize: float = 2.0
    #: ceiling on the longest side in "scale by" mode; 0 = none
    max_side: int = 0
    upscaling_resize_w: int = 1024
    upscaling_resize_h: int = 1024
    upscaling_crop: bool = True
    upscaler_1: str = "Lanczos"
    upscaler_2: str = "None"
    extras_upscaler_2_visibility: float = 0.0
    save: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# pixels
# ---------------------------------------------------------------------------
def _as_pil(data):
    """A PIL image out of a PIL image, raw bytes, or base64 text."""
    import base64
    import binascii
    import io

    from PIL import Image

    if data is None:
        raise ValueError("extras needs an image")
    if hasattr(data, "convert") and hasattr(data, "size"):
        return data
    if isinstance(data, str):
        text = data.strip()
        if text.startswith("data:"):
            _, _, text = text.partition(",")
        text = "".join(text.split())
        try:
            data = base64.b64decode(text)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"could not decode that image: {exc}") from exc
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"cannot read an image from {type(data).__name__}")

    try:
        image = Image.open(io.BytesIO(bytes(data)))
        image.load()
    except Exception as exc:
        raise ValueError(f"could not read that image: {exc}") from exc
    return image


def _to_tensor(image):
    """One PIL image as comfy's BHWC float tensor in 0..1."""
    import numpy as np
    import torch

    array = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(array)[None, ...]


def _to_pil(tensor):
    from . import output

    return output.tensor_to_images(tensor)[0]


def _lanczos(image, width: int, height: int):
    from PIL import Image

    if (image.width, image.height) == (int(width), int(height)):
        return image
    return image.resize((int(width), int(height)), Image.LANCZOS)


def upscale_one(image, name: str, width: int, height: int):
    """Take one image to ``width x height`` with the named upscaler.

    Lanczos and Nearest are a single pixel-space resize. A model runs as many
    times as :func:`passes_needed` says, stopping early if a pass fails to
    change the size at all, and Lanczos brings whatever comes out to the exact
    size -- which is how a 4x model serves a 2x request.
    """
    from . import upscalers

    width, height = int(width), int(height)
    if (image.width, image.height) == (width, height):
        return image

    kind = upscalers.kind_of(name)
    if kind == "pixel":
        out = upscalers.upscale_pixels(_to_tensor(image), width, height, name)
        return _to_pil(out)
    if kind == "latent":  # pragma: no cover - refused by the API
        raise ValueError(f"{name} is a hires-fix mode, not an Extras upscaler")

    model = upscalers.load_model(name)
    model_scale = float(getattr(model, "scale", 2) or 2)
    current = image
    for _ in range(passes_needed(current.width, current.height, width, height, model_scale)):
        target_w = max(1, int(round(current.width * model_scale)))
        target_h = max(1, int(round(current.height * model_scale)))
        stepped = _to_pil(
            upscalers.upscale_with_model(_to_tensor(current), name, target_w, target_h)
        )
        if (stepped.width, stepped.height) == (current.width, current.height):
            break  # the model is not actually enlarging; stop rather than loop
        current = stepped

    return _lanczos(current, width, height)


def _one_pass(image, name: str, work_w: int, work_h: int, crop):
    result = upscale_one(image, name, work_w, work_h)
    if crop is not None:
        result = result.crop(crop)
    return result.convert("RGB")


# ---------------------------------------------------------------------------
# the upscale itself -- no saving, no events, no unloading
# ---------------------------------------------------------------------------
def upscale_steps(request: ExtrasRequest) -> int:
    """How many upscaler passes *request* asks for: one, or two with a blend."""
    alpha = blend_alpha(request.extras_upscaler_2_visibility)
    return 2 if (request.upscaler_2 and request.upscaler_2 != "None" and alpha > 0) else 1


def upscale_image(
    image,
    request: ExtrasRequest,
    on_step: Callable[[int, int], None] | None = None,
) -> tuple[Any, str]:
    """Upscale one PIL image and return ``(image, infotext line)``.

    Nothing is written, nothing is emitted and no model is unloaded -- the
    caller owns all three. This is the part the Extras tab and the
    post-generation upscale share; :func:`process` is the Extras tab's wrapper
    around it.
    """
    from PIL import Image

    source = image.convert("RGB")
    work_w, work_h, crop = plan_sizes(
        source.width,
        source.height,
        request.resize_mode,
        request.upscaling_resize,
        request.upscaling_resize_w,
        request.upscaling_resize_h,
        request.upscaling_crop,
        getattr(request, "max_side", 0),
    )
    alpha = blend_alpha(request.extras_upscaler_2_visibility)
    second = request.upscaler_2 if request.upscaler_2 != "None" and alpha > 0 else None
    steps = 2 if second else 1

    result = _one_pass(source, request.upscaler_1, work_w, work_h, crop)
    if on_step is not None:
        on_step(1, steps)

    if second:
        other = _one_pass(source, second, work_w, work_h, crop)
        if other.size != result.size:  # pragma: no cover - defensive
            other = _lanczos(other, result.width, result.height)
        result = Image.blend(result, other, alpha)
        if on_step is not None:
            on_step(2, steps)

    line = postprocess_lines(
        request.resize_mode,
        request.upscaling_resize,
        result.width,
        result.height,
        request.upscaler_1,
        request.upscaler_2,
        alpha,
    )
    return result, line


# ---------------------------------------------------------------------------
# the job
# ---------------------------------------------------------------------------
def process(
    request: ExtrasRequest,
    emit: Callable[[dict], None] | None = None,
    interrupt: Any = None,
) -> dict[str, Any]:
    """Run one Extras job and return the same shape a generation job does."""
    from . import output, upscalers

    started = time.time()
    source = _as_pil(request.image)
    carried = source.info.get("parameters") if isinstance(source.info, dict) else None
    source = source.convert("RGB")

    steps = upscale_steps(request)

    if emit is not None:
        emit({"type": "job_start", "job_id": request.job_id, "steps": steps})

    def on_step(step: int, total: int) -> None:
        if emit is not None:
            emit(
                {
                    "type": "progress",
                    "job_id": request.job_id,
                    "step": step,
                    "steps": total,
                    "progress": step / total,
                }
            )

    try:
        result, line = upscale_image(source, request, on_step=on_step)
    except Exception as exc:
        log.error("extras failed: %s", exc)
        if emit is not None:
            emit(
                {
                    "type": "job_end",
                    "job_id": request.job_id,
                    "status": "error",
                    "error": str(exc),
                }
            )
        raise
    finally:
        # Nothing else in the process wants a spandrel model resident, and an
        # Extras run is usually the only thing on the card.
        upscalers.unload_models()

    infotext = append_infotext(carried if isinstance(carried, str) else "", line)

    if request.save:
        saved = output.save_image(result, infotext, 0, kind="extras")
    else:
        saved = {"path": "", "relative": "", "url": "", "name": ""}

    elapsed = time.time() - started
    log.info(
        "extras: %sx%s -> %sx%s with %s in %.1fs",
        source.width,
        source.height,
        result.width,
        result.height,
        request.upscaler_1,
        elapsed,
    )
    if emit is not None:
        emit(
            {
                "type": "job_end",
                "job_id": request.job_id,
                "status": "completed",
                "images": [saved],
                "elapsed": round(elapsed, 2),
            }
        )
    return {
        "status": "completed",
        "job_id": request.job_id,
        "images": [saved],
        "infotexts": [infotext],
        "seeds": [],
        "elapsed": elapsed,
    }
