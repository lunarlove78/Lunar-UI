"""Performance switches, applied once when the worker starts.

Everything here is settings-driven and every one of them degrades gracefully:
a missing SageAttention, a Triton that will not build, a GPU that does not do
bf16 -- none of it is allowed to stop a generation, it just logs and carries
on with the safe path.

The allocator choice (``PYTORCH_CUDA_ALLOC_CONF``) is *not* here: it has to be
set before torch is imported at all, so it lives in :mod:`lunar.core.env`.
"""

from __future__ import annotations

from typing import Any

from ..core.log import get_logger
from ..core.settings import get_settings

log = get_logger(__name__)

_applied: dict[str, Any] | None = None


def applied() -> dict[str, Any]:
    return dict(_applied or {})


def apply(force: bool = False) -> dict[str, Any]:
    """Apply the torch-level performance settings. Idempotent."""
    global _applied
    if _applied is not None and not force:
        return dict(_applied)

    import torch

    settings = get_settings()
    report: dict[str, Any] = {}

    if settings.get_bool("performance.allow_tf32", True):
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            report["tf32"] = True
        except Exception:  # pragma: no cover - CPU-only build
            report["tf32"] = False

    try:
        torch.backends.cudnn.benchmark = settings.get_bool(
            "performance.cudnn_benchmark", False
        )
        report["cudnn_benchmark"] = torch.backends.cudnn.benchmark
    except Exception:  # pragma: no cover
        report["cudnn_benchmark"] = False

    report["attention"] = _report_attention()
    report["channels_last"] = settings.get_bool("performance.channels_last", False)
    report["torch_compile"] = settings.get_bool("performance.torch_compile", False)
    report["compile_available"] = _triton_available()

    if report["torch_compile"] and not report["compile_available"]:
        log.warning(
            "performance.torch_compile is on but Triton is not usable here; "
            "the UNet will run uncompiled"
        )

    _applied = report
    log.info(
        "perf: attention=%s channels_last=%s compile=%s tf32=%s",
        report["attention"],
        report["channels_last"],
        report["torch_compile"] and report["compile_available"],
        report.get("tf32"),
    )
    return dict(report)


def _report_attention() -> str:
    """Whatever comfy_boot already decided; this only reads it back."""
    from .comfy_boot import boot_info

    return boot_info().get("attention", "sdpa")


def _triton_available() -> bool:
    try:
        import importlib.util

        if importlib.util.find_spec("triton") is None:
            return False
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover
        return False


# ---------------------------------------------------------------------------
# per-model tweaks
# ---------------------------------------------------------------------------
def prepare_model(model: Any) -> Any:
    """Apply channels_last and torch.compile to a freshly loaded UNet.

    ``channels_last`` helps the convolution-heavy SD/SDXL UNet on tensor-core
    cards; ``torch.compile`` can help more but costs a long first run and
    needs Triton, so it stays off by default.
    """
    settings = get_settings()
    report = apply()

    if settings.get_bool("performance.channels_last", False):
        try:
            import torch

            model.model.to(memory_format=torch.channels_last)
        except Exception:  # pragma: no cover
            log.debug("channels_last could not be applied", exc_info=True)

    if settings.get_bool("performance.torch_compile", False) and report.get(
        "compile_available"
    ):
        try:
            import torch

            inner = model.get_model_object("diffusion_model")
            compiled = torch.compile(inner, dynamic=True)
            model = model.clone()
            model.add_object_patch("diffusion_model", compiled)
            log.info("UNet compiled with torch.compile")
        except Exception:
            log.warning("torch.compile failed; continuing uncompiled", exc_info=True)

    return model


# ---------------------------------------------------------------------------
# interrupt plumbing
# ---------------------------------------------------------------------------
def bind_interrupt(event) -> None:
    """Tie Lunar's interrupt Event to comfy's own interrupt flag.

    comfy checks ``throw_exception_if_processing_interrupted()`` inside the
    sampler loop *and* inside VAE decode, which is what makes a soft stop land
    within one step instead of at the end of the job.
    """
    import comfy.model_management as mm

    mm.interrupt_current_processing(False)
    if event is not None and event.is_set():
        mm.interrupt_current_processing(True)


def raise_if_interrupted(event) -> None:
    import comfy.model_management as mm

    if event is not None and event.is_set():
        mm.interrupt_current_processing(True)
        raise mm.InterruptProcessingException()


def clear_interrupt() -> None:
    import comfy.model_management as mm

    mm.interrupt_current_processing(False)


# ---------------------------------------------------------------------------
# skip: stop sampling now and keep what there is
# ---------------------------------------------------------------------------
#: the worker's skip Event. None outside a worker, where nothing can skip.
_skip_event = None


class SkipSampling(Exception):
    """Raised from the step callback to end a sampling pass early.

    Carries the sampler's current estimate of the finished latent, which is
    what gets decoded and saved. Unlike an interrupt this is not a
    cancellation: the batch it lands in still produces its pictures.
    """

    def __init__(self, denoised) -> None:
        super().__init__("sampling skipped")
        self.denoised = denoised


def bind_skip(event) -> None:
    global _skip_event
    _skip_event = event


def skip_requested() -> bool:
    return _skip_event is not None and _skip_event.is_set()


def clear_skip() -> None:
    if _skip_event is not None:
        _skip_event.clear()
