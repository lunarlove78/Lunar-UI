"""Hires-fix upscalers: latent, plain pixel, and spandrel model files.

Forge Classic offers three kinds and Lunar matches the list exactly, because
the choice changes the result enough that people remember which one they used
and expect the same name to mean the same thing.

* **Latent** modes resize the latent itself, then re-noise and re-sample.
  Cheap, and the one people reach for by default.
* **Lanczos / Nearest** decode to pixels, resize, re-encode. No model needed.
* **Model** entries are whatever sits in ``models/upscale``, loaded through
  spandrel (ESRGAN, SwinIR, DAT, ...) and run tiled so a 4x pass on a 1024px
  image does not need 20 GB.
"""

from __future__ import annotations

import threading
from typing import Any

from ..core.log import get_logger

log = get_logger(__name__)

#: display name -> torch interpolate mode + antialias flag
LATENT_MODES: dict[str, tuple[str, bool]] = {
    "Latent": ("bilinear", False),
    "Latent (antialiased)": ("bilinear", True),
    "Latent (bicubic)": ("bicubic", False),
    "Latent (bicubic antialiased)": ("bicubic", True),
    "Latent (nearest)": ("nearest", False),
    "Latent (nearest-exact)": ("nearest-exact", False),
    "Latent (bislerp)": ("bislerp", False),
}

#: display name -> comfy ``common_upscale`` method, in pixel space
PIXEL_MODES: dict[str, str] = {
    "None": "bilinear",
    "Lanczos": "lanczos",
    "Nearest": "nearest-exact",
}

_lock = threading.RLock()
_loaded: dict[str, Any] = {}


def upscaler_list() -> list[dict[str, str]]:
    """Everything the hires-fix upscaler dropdown should contain."""
    from . import models

    out = [{"id": name, "label": name, "kind": "latent"} for name in LATENT_MODES]
    out += [{"id": name, "label": name, "kind": "pixel"} for name in PIXEL_MODES]
    out += [
        {"id": name, "label": name, "kind": "model"}
        for name in models.scan("upscale")
    ]
    return out


def kind_of(name: str) -> str:
    if name in LATENT_MODES:
        return "latent"
    if name in PIXEL_MODES:
        return "pixel"
    return "model"


# ---------------------------------------------------------------------------
# latent
# ---------------------------------------------------------------------------
def upscale_latent(samples, width: int, height: int, method: str = "Latent"):
    """Resize a latent tensor to ``width x height`` *pixels* (÷8 internally)."""
    import torch

    import comfy.utils

    mode, antialias = LATENT_MODES.get(method, LATENT_MODES["Latent"])
    target_w = max(1, width // 8)
    target_h = max(1, height // 8)

    if mode == "bislerp":
        return comfy.utils.bislerp(samples, target_w, target_h)
    if antialias:
        return torch.nn.functional.interpolate(
            samples, size=(target_h, target_w), mode=mode, antialias=True
        )
    if mode in {"nearest", "nearest-exact"}:
        return torch.nn.functional.interpolate(
            samples, size=(target_h, target_w), mode=mode
        )
    return torch.nn.functional.interpolate(
        samples, size=(target_h, target_w), mode=mode, align_corners=False
    )


# ---------------------------------------------------------------------------
# pixel
# ---------------------------------------------------------------------------
def upscale_pixels(images, width: int, height: int, method: str = "Lanczos"):
    """*images* is comfy's BHWC float tensor in 0..1."""
    import comfy.utils

    mode = PIXEL_MODES.get(method, "bilinear")
    moved = images.movedim(-1, 1)
    out = comfy.utils.common_upscale(moved, width, height, mode, "disabled")
    return out.movedim(1, -1)


# ---------------------------------------------------------------------------
# spandrel models
# ---------------------------------------------------------------------------
def load_model(name: str):
    """Load (and cache) an upscaler from ``models/upscale``."""
    from . import models

    with _lock:
        if name in _loaded:
            return _loaded[name]

        import spandrel

        import comfy.utils

        path = models.resolve("upscale", name)
        state_dict = comfy.utils.load_torch_file(str(path), safe_load=True)
        if "module.layers.0.residual_group.blocks.0.norm1.weight" in state_dict:
            state_dict = comfy.utils.state_dict_prefix_replace(
                state_dict, {"module.": ""}
            )
        descriptor = spandrel.ModelLoader().load_from_state_dict(state_dict)
        model = descriptor.eval()
        _loaded[name] = model
        log.info("upscaler %s loaded (x%s)", name, getattr(model, "scale", "?"))
        return model


def unload_models() -> None:
    with _lock:
        _loaded.clear()


def upscale_with_model(images, name: str, width: int, height: int):
    """Run a spandrel upscaler, tiled, then resize to the requested size.

    The tile size halves and retries on OOM, which is what makes a 4x model
    usable on a large image without a dedicated "tile size" setting.
    """
    import torch

    import comfy.model_management as mm
    import comfy.utils

    model = load_model(name)
    device = mm.get_torch_device()

    moved = images.movedim(-1, -3).to(device)
    model.to(device)

    tile = 512
    overlap = 32
    last_error: Exception | None = None
    try:
        while tile >= 128:
            try:
                out = comfy.utils.tiled_scale(
                    moved,
                    lambda batch: model(batch),
                    tile_x=tile,
                    tile_y=tile,
                    overlap=overlap,
                    upscale_amount=model.scale,
                    output_device=mm.intermediate_device(),
                )
                break
            except mm.OOM_EXCEPTION as exc:  # pragma: no cover - needs a real OOM
                last_error = exc
                tile //= 2
                log.warning("upscaler OOM, retrying with tile=%s", tile)
                mm.soft_empty_cache()
        else:  # pragma: no cover
            raise last_error or RuntimeError("upscaler ran out of memory")
    finally:
        model.to("cpu")

    out = torch.clamp(out.movedim(-3, -1), min=0.0, max=1.0)
    if out.shape[-2] != width or out.shape[-3] != height:
        out = upscale_pixels(out, width, height, "Lanczos")
    return out
