"""Live previews: what the image looks like part-way through sampling.

Two decoders, in order of preference:

* **TAESD** -- a ~5 MB distilled decoder that produces a genuinely
  recognisable image. Lunar downloads the matching decoder into
  ``models/taesd`` the first time it needs one, and says so in the log.
* **latent2rgb** -- a 4x3 matrix multiply. Free, always available, and looks
  like a blurry thumbnail. Used when TAESD is disabled, when the download
  fails, and on any arch that has no TAESD decoder.

Previews are encoded as small JPEGs and pushed over the worker's event
channel, so they cost bandwidth rather than VRAM.
"""

from __future__ import annotations

import io
import threading
import urllib.error
import urllib.request
from typing import Any

from ..core.log import get_logger
from ..core.settings import get_settings

log = get_logger(__name__)

TAESD_BASE_URL = "https://github.com/madebyollin/taesd/raw/main/"

#: comfy's ``latent_format.taesd_decoder_name`` -> the upstream file name
TAESD_FILES = {
    "taesd_decoder": "taesd_decoder.pth",
    "taesdxl_decoder": "taesdxl_decoder.pth",
    "taesd3_decoder": "taesd3_decoder.pth",
    "taef1_decoder": "taef1_decoder.pth",
}

#: the longest edge a preview JPEG is allowed to have
MAX_PREVIEW_EDGE = 512

_lock = threading.RLock()
_taesd_cache: dict[str, Any] = {}
_download_failed: set[str] = set()


# ---------------------------------------------------------------------------
# TAESD
# ---------------------------------------------------------------------------
def taesd_path(decoder_name: str):
    from . import models

    filename = TAESD_FILES.get(decoder_name, f"{decoder_name}.pth")
    searched = models.folders("taesd")
    for folder in searched:
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    # Nothing has it yet: the primary folder is where a download would land.
    return searched[0] / filename


def ensure_taesd_file(decoder_name: str):
    """Return the local decoder path, downloading it once if it is missing."""
    path = taesd_path(decoder_name)
    if path.is_file():
        return path
    if decoder_name in _download_failed:
        return None
    if decoder_name not in TAESD_FILES:
        # comfy names a decoder for families madebyollin's repo does not
        # publish (Wan 2.1's "lighttaew2_1", for one). Guessing the URL only
        # buys a 404 and a warning, so go straight to latent2rgb.
        log.info(
            "no published TAESD decoder for %s; using the latent2rgb preview",
            decoder_name,
        )
        _download_failed.add(decoder_name)
        return None
    if not get_settings().get_bool("ui.taesd_autodownload", True):
        log.info("TAESD decoder %s is missing and autodownload is off", decoder_name)
        _download_failed.add(decoder_name)
        return None

    url = TAESD_BASE_URL + TAESD_FILES.get(decoder_name, f"{decoder_name}.pth")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    log.info("downloading TAESD decoder %s from %s (~5 MB)", decoder_name, url)
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        if len(data) < 1024:
            raise ValueError(f"suspiciously small download ({len(data)} bytes)")
        partial.write_bytes(data)
        partial.replace(path)
        log.info("TAESD decoder saved to %s (%.1f MB)", path, len(data) / 1e6)
        return path
    except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
        log.warning(
            "TAESD download failed (%s); falling back to the latent2rgb preview",
            exc,
        )
        _download_failed.add(decoder_name)
        try:
            partial.unlink(missing_ok=True)
        except OSError:  # pragma: no cover
            pass
        return None


def load_taesd(latent_format) -> Any | None:
    decoder_name = getattr(latent_format, "taesd_decoder_name", None)
    if not decoder_name:
        return None

    with _lock:
        if decoder_name in _taesd_cache:
            return _taesd_cache[decoder_name]

        path = ensure_taesd_file(decoder_name)
        if path is None:
            return None
        try:
            import comfy.model_management as mm
            from comfy.taesd.taesd import TAESD

            model = TAESD(
                decoder_path=str(path),
                latent_channels=getattr(latent_format, "latent_channels", 4),
            )
            model = model.to(mm.get_torch_device()).eval()
        except Exception:
            log.exception("TAESD decoder %s could not be loaded", decoder_name)
            _download_failed.add(decoder_name)
            return None
        _taesd_cache[decoder_name] = model
        return model


def unload() -> None:
    with _lock:
        _taesd_cache.clear()


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------
def _to_pil(tensor):
    """comfy-style BCHW float in -1..1 (or 0..1) -> a PIL image."""
    import numpy as np
    from PIL import Image

    array = tensor[0].detach().float().cpu()
    if array.shape[0] in (1, 3, 4):
        array = array.movedim(0, -1)
    array = array.numpy()
    if array.min() < -0.01:
        array = array * 0.5 + 0.5
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    if array.shape[-1] == 1:
        array = array.repeat(3, axis=-1)
    return Image.fromarray(array[:, :, :3])


def latent2rgb(latent, latent_format) -> Any | None:
    """The cheap preview: a per-channel linear map to RGB."""
    import torch

    factors = getattr(latent_format, "latent_rgb_factors", None)
    if not factors:
        return None

    weights = torch.tensor(
        factors, dtype=latent.dtype, device=latent.device
    )  # (channels, 3)
    channels = min(weights.shape[0], latent.shape[1])
    flat = latent[:1, :channels].movedim(1, -1)  # (1, H, W, C)
    rgb = flat @ weights[:channels]

    bias = getattr(latent_format, "latent_rgb_factors_bias", None)
    if bias:
        rgb = rgb + torch.tensor(bias, dtype=rgb.dtype, device=rgb.device)

    rgb = (rgb + 1.0) * 0.5
    return _to_pil(rgb.movedim(-1, 1))


def decode_preview(latent, latent_format, method: str = "taesd"):
    """A PIL image for *latent*, or ``None`` if previews are off."""
    import torch

    method = (method or "taesd").lower()
    if method in {"none", "off", ""}:
        return None

    # A [B, C, T, H, W] latent (the video-shaped formats, Wan 2.1 among them)
    # previews as its first frame; everything below works in BCHW.
    if latent.ndim == 5:
        latent = latent[:, :, 0]

    if method == "taesd":
        model = load_taesd(latent_format)
        if model is not None:
            try:
                with torch.no_grad():
                    sample = latent[:1].to(
                        next(model.parameters()).device,
                        next(model.parameters()).dtype,
                    )
                    decoded = model.decode(sample)
                return _to_pil(decoded)
            except Exception:
                log.exception("TAESD decode failed; using latent2rgb from now on")
                unload()

    return latent2rgb(latent, latent_format)


def to_jpeg(image, quality: int = 70, max_edge: int = MAX_PREVIEW_EDGE) -> bytes:
    if image is None:
        return b""
    width, height = image.size
    longest = max(width, height)
    if longest > max_edge:
        scale = max_edge / longest
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale)))
        )
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# the sampler-side helper
# ---------------------------------------------------------------------------
class PreviewEmitter:
    """Turns sampler callbacks into preview events, at the configured rate."""

    def __init__(self, emit, latent_format, method: str = "taesd", every: int = 1):
        self.emit = emit
        self.latent_format = latent_format
        self.method = method
        self.every = max(1, int(every or 1))
        self.enabled = method not in {"none", "off", ""} and emit is not None
        self.kind = method if self.enabled else "none"

    def should_send(self, step: int, total: int) -> bool:
        if not self.enabled:
            return False
        return step % self.every == 0 or step >= total - 1

    def send(self, job_id: str, step: int, total: int, denoised) -> None:
        if not self.enabled:
            return
        try:
            image = decode_preview(denoised, self.latent_format, self.method)
            data = to_jpeg(image)
        except Exception:  # pragma: no cover - a preview must never kill a job
            log.debug("preview failed at step %s", step, exc_info=True)
            return
        if not data:
            return
        import base64

        self.emit(
            {
                "type": "preview",
                "job_id": job_id,
                "step": step,
                "steps": total,
                "format": "jpeg",
                "data": base64.b64encode(data).decode("ascii"),
            }
        )
