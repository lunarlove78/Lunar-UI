"""VRAM headroom: a hard cap, live reporting and warnings.

A diffusion WebUI will happily take the whole card, which is fine on a
dedicated box and miserable on the machine you are also using. Three things
here keep that in check:

* **`performance.max_vram_gb`** -- a hard ceiling applied once at worker
  start via ``torch.cuda.set_per_process_memory_fraction``. Past it the
  worker gets a normal CUDA OOM (which the pipeline already handles by
  unloading and reporting) instead of pushing the desktop out of VRAM.
  ``0`` means no cap, which stays the default.
* **`performance.vram_warn_percent`** -- usage above this emits one
  ``vram_warning`` event per job and logs it.
* a **pre-flight estimate** before each job, so "this is going to be tight"
  arrives before the wait rather than after it.

On top of that it owns the two decisions the VAE passes need:
:func:`should_tile_vae` (whole-image or tiles, decided from the estimate
rather than from an OOM that may never arrive) and :func:`free_for_vae`
(push the UNet and text encoders back to system RAM so the VAE fits).

Everything here reads torch's own counters plus ``cudaMemGetInfo``; none of
it shells out to ``nvidia-smi``, so it is cheap enough to call every step.
"""

from __future__ import annotations

from typing import Any, Callable

from ..core.log import get_logger
from ..core.settings import get_settings

log = get_logger(__name__)

GB = 1024**3

#: Rough bytes of working memory per latent pixel per image, for an SDXL-class
#: UNet in fp16. Calibrated against a measured 1024x1024 batch-1 run; it is a
#: sanity check for the pre-flight warning, not an allocator.
BYTES_PER_LATENT_PIXEL = 150_000

#: Weights resident during a job: UNet + both text encoders + VAE, fp16.
BASE_MODEL_BYTES = 7 * GB

_cap_applied: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# the cap
# ---------------------------------------------------------------------------
def apply_cap(force: bool = False) -> dict[str, Any]:
    """Apply ``performance.max_vram_gb``. Idempotent; safe without CUDA."""
    global _cap_applied
    if _cap_applied is not None and not force:
        return dict(_cap_applied)

    import torch

    limit_gb = get_settings().get_float("performance.max_vram_gb", 0.0)
    report: dict[str, Any] = {"cap_gb": 0.0, "applied": False}

    if not torch.cuda.is_available():
        _cap_applied = report
        return dict(report)

    total = torch.cuda.get_device_properties(0).total_memory
    if limit_gb and limit_gb > 0:
        fraction = min(1.0, (limit_gb * GB) / total)
        try:
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            report.update(cap_gb=round(limit_gb, 2), applied=True, fraction=fraction)
            log.warning(
                "VRAM capped at %.1f GB of %.1f GB (%.0f%%); jobs that need more "
                "will report an out-of-memory error instead of taking the card",
                limit_gb,
                total / GB,
                fraction * 100,
            )
        except Exception:  # pragma: no cover - old torch
            log.warning("could not apply the VRAM cap", exc_info=True)

    report["total_gb"] = round(total / GB, 2)
    _cap_applied = report
    return dict(report)


def cap_bytes() -> int:
    """The effective ceiling in bytes: the cap if set, else the card."""
    info = apply_cap()
    if info.get("applied"):
        return int(info["cap_gb"] * GB)
    return int(info.get("total_gb", 0) * GB)


# ---------------------------------------------------------------------------
# sharing the card with a training run
# ---------------------------------------------------------------------------
#: comfy's own (vram_state, EXTRA_RESERVED_VRAM), kept while a run borrows them
_before_training: tuple[Any, Any] | None = None


def share_with_training(reserve_gb: float | None) -> None:
    """Make comfy plan around a training run, or put it back when it is over.

    comfy reads the card's free memory, so it already sees what training holds
    right now -- but in its high-VRAM mode it loads whole models regardless.
    During a run it is dropped to the normal mode, which loads only what fits,
    and *reserve_gb* on top is left free for training to grow into.
    """
    global _before_training
    if reserve_gb is None and _before_training is None:
        return

    import comfy.model_management as mm

    if _before_training is None:
        _before_training = (mm.vram_state, mm.EXTRA_RESERVED_VRAM)
    state, reserved = _before_training
    if reserve_gb is None:
        _before_training = None
    else:
        reserved = reserved + int(reserve_gb * GB)
        if state == mm.VRAMState.HIGH_VRAM:
            state = mm.VRAMState.NORMAL_VRAM

    if mm.vram_state != state:
        # Loaded models remember where the old mode told them to offload to.
        from . import models

        models.unload_all()
        mm.vram_state = state
    mm.EXTRA_RESERVED_VRAM = reserved


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def snapshot() -> dict[str, Any]:
    """Current / peak / total VRAM, in bytes, plus the percentage in use."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False}
    except Exception:  # pragma: no cover
        return {"available": False}

    free, total = torch.cuda.mem_get_info(0)
    reserved = int(torch.cuda.memory_reserved(0))
    ceiling = cap_bytes() or total

    return {
        "available": True,
        "reserved": reserved,
        "allocated": int(torch.cuda.memory_allocated(0)),
        "peak_reserved": int(torch.cuda.max_memory_reserved(0)),
        "peak_allocated": int(torch.cuda.max_memory_allocated(0)),
        "free": int(free),
        "total": int(total),
        "used": int(total - free),
        "cap": int(ceiling),
        "percent": round(100.0 * (total - free) / max(1, total), 1),
        "percent_of_cap": round(100.0 * reserved / max(1, ceiling), 1),
    }


def reset_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
    except Exception:  # pragma: no cover
        pass


def stage(label: str) -> dict[str, Any]:
    """Log VRAM at a named point in a job.

    Off unless ``performance.log_vram_stages`` is on: this is the instrument
    you turn on when a job is using more than it should, not something every
    generation should be writing to the log.
    """
    if not get_settings().get_bool("performance.log_vram_stages", False):
        return {}
    usage = snapshot()
    if not usage.get("available"):
        return {}
    log.info(
        "vram %-28s allocated %5.2f GB  reserved %5.2f GB  free %5.2f GB  card %4.1f%%",
        label,
        usage["allocated"] / GB,
        usage["reserved"] / GB,
        usage["free"] / GB,
        usage["percent"],
    )
    return usage


def free_vram() -> int:
    """Bytes actually available to this job.

    comfy's own reading, which already counts what the allocator is holding
    but could hand back -- clamped to what is left under
    ``performance.max_vram_gb``. That cap is enforced with
    ``set_per_process_memory_fraction``, which comfy cannot see, so without
    the clamp every decision here would be made against a card that is
    bigger than the one the process is allowed to use.
    """
    try:
        import comfy.model_management as mm

        free = int(mm.get_free_memory(mm.get_torch_device()))
    except Exception:  # pragma: no cover - no comfy, or no CUDA
        free = int(snapshot().get("free", 0))

    info = apply_cap()
    if info.get("applied"):
        usage = snapshot()
        if usage.get("available"):
            free = min(free, max(0, usage["cap"] - usage["reserved"]))
    return free


# ---------------------------------------------------------------------------
# the VAE passes
# ---------------------------------------------------------------------------
#: Fraction of free VRAM a whole-image VAE pass may claim before Lunar makes
#: room or switches to tiles. Not 1.0: the estimate is comfy's own rough one
#: and the caching allocator wants slack on top of it.
VAE_HEADROOM = 0.9


def tiled_vae_threshold_px() -> int:
    return get_settings().get_int(
        "performance.tiled_vae_threshold_px", 1536 * 1536
    )


def vae_memory_required(vae: Any, shape, op: str) -> int:
    """comfy's own estimate for one decode/encode of *shape*, in bytes.

    *shape* is BCHW in both directions: the latent for a decode, the pixel
    tensor for an encode (comfy's ``encode`` moves BHWC to BCHW before it
    asks, so callers must do the same).

    Per *image*, not per batch: comfy's own estimators ignore the batch
    dimension and it then splits the batch into as many chunks of this size
    as free memory allows, so this is the figure its own decisions use and
    the one to compare against.
    """
    try:
        estimator = (
            vae.memory_used_decode if op == "decode" else vae.memory_used_encode
        )
        return int(estimator(tuple(shape), vae.vae_dtype))
    except Exception:  # pragma: no cover - an exotic VAE without an estimator
        return 0


def should_tile_vae(vae: Any, shape, op: str, pixels: int) -> tuple[bool, str]:
    """Decide tiled vs whole-image *before* the pass, not after an OOM.

    comfy retries tiled when a decode raises, but on Windows the default
    "CUDA - Sysmem Fallback Policy" means a decode that does not fit never
    raises: it spills into system RAM over PCIe and the job looks hung. So
    the choice is taken from the estimate. Returns ``(tiled, why)``.
    """
    threshold = tiled_vae_threshold_px()
    if threshold and pixels > threshold:
        return True, (
            f"{pixels / 1e6:.1f} MP is over the "
            f"{threshold / 1e6:.1f} MP tiling threshold"
        )
    needed = vae_memory_required(vae, shape, op)
    if not needed:
        return False, ""
    free = free_vram()
    if needed > free * VAE_HEADROOM:
        return True, (
            f"needs about {needed / GB:.1f} GB, only {free / GB:.1f} GB free"
        )
    return False, ""


def free_for_vae() -> int:
    """Push the UNet and text encoders off the GPU. Returns bytes recovered.

    Not an unload: the weights move to system RAM and comfy pages them back
    for the next sampling pass. That reload costs a second or two and buys
    the VAE the several GB it needs at 2K and above.
    """
    try:
        import comfy.model_management as mm
    except Exception:  # pragma: no cover
        return 0

    before = free_vram()
    try:
        mm.free_memory(1e30, mm.get_torch_device())
        mm.soft_empty_cache()
    except Exception:  # pragma: no cover - never fail a job over a cleanup
        log.debug("could not free models before the VAE pass", exc_info=True)
        return 0
    return max(0, free_vram() - before)


# ---------------------------------------------------------------------------
# warnings
# ---------------------------------------------------------------------------
def warn_threshold() -> float:
    return get_settings().get_float("performance.vram_warn_percent", 90.0)


def over_threshold(usage: dict[str, Any], threshold: float | None = None) -> bool:
    if not usage.get("available"):
        return False
    if threshold is None:
        threshold = warn_threshold()
    if threshold <= 0:
        return False
    return max(usage.get("percent", 0.0), usage.get("percent_of_cap", 0.0)) >= threshold


class VramWatch:
    """Emits at most one ``vram_warning`` per job, so /ws is not spammed."""

    def __init__(self, emit: Callable[[dict], None] | None, job_id: str = ""):
        self.emit = emit
        self.job_id = job_id
        self.warned = False
        self.threshold = warn_threshold()

    def check(self) -> dict[str, Any] | None:
        if self.warned:
            return None
        usage = snapshot()
        if not over_threshold(usage, self.threshold):
            return None
        self.warned = True
        message = (
            "VRAM is at {percent:.0f}% ({used:.1f} of {total:.1f} GB). "
            "Other applications may start stuttering."
        ).format(
            percent=usage["percent"],
            used=usage["used"] / GB,
            total=usage["total"] / GB,
        )
        log.warning("%s", message)
        event = {
            "type": "vram_warning",
            "job_id": self.job_id,
            "level": "high",
            "message": message,
            "usage": usage,
        }
        if self.emit is not None:
            self.emit(event)
        return event


# ---------------------------------------------------------------------------
# pre-flight
# ---------------------------------------------------------------------------
def estimate_job(
    width: int,
    height: int,
    batch_size: int = 1,
    hires_scale: float = 1.0,
    include_weights: bool = True,
) -> int:
    """A rough byte estimate for one job. Deliberately approximate.

    The hires pass is the expensive one, so the estimate is taken at the
    *final* resolution rather than the first-pass one.
    """
    scale = max(1.0, float(hires_scale or 1.0))
    latent_pixels = (int(width * scale) // 8) * (int(height * scale) // 8)
    working = latent_pixels * max(1, int(batch_size)) * BYTES_PER_LATENT_PIXEL
    return int(working + (BASE_MODEL_BYTES if include_weights else 0))


def preflight(
    width: int,
    height: int,
    batch_size: int = 1,
    hires_scale: float = 1.0,
    emit: Callable[[dict], None] | None = None,
    job_id: str = "",
) -> dict[str, Any] | None:
    """Warn before a job that looks too big. Never blocks it.

    comfy falls back to tiled VAE decoding and can often finish anyway, so
    this is advice, not a gate.
    """
    usage = snapshot()
    if not usage.get("available"):
        return None

    needed = estimate_job(width, height, batch_size, hires_scale)
    headroom = min(usage["free"] + usage["reserved"], usage["cap"])
    if needed <= headroom:
        return None

    message = (
        "This job is estimated to need about {need:.1f} GB but only "
        "{have:.1f} GB is available{capped}. It will still run -- tiled VAE "
        "decoding usually saves it -- but it may be slow or fail."
    ).format(
        need=needed / GB,
        have=headroom / GB,
        capped=" under the current cap" if usage["cap"] < usage["total"] else "",
    )
    log.warning("%s", message)
    event = {
        "type": "vram_warning",
        "job_id": job_id,
        "level": "preflight",
        "message": message,
        "estimated": needed,
        "available": headroom,
        "usage": usage,
    }
    if emit is not None:
        emit(event)
    return event
