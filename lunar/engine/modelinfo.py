"""What family a model file belongs to, read off the file itself.

A safetensors file starts with its own index: eight bytes of little-endian
length, then that many bytes of JSON naming every tensor and, under
``__metadata__``, whatever the tool that wrote it chose to record. That header
is a few hundred kilobytes at worst, so the base type can be told from a 10 GB
checkpoint without reading the weights -- which is what lets the model picker
mark every entry in the list rather than only the one that is resident.

Only three marks are made: ``anima``, ``sdxl`` and ``sdxl-vpred``. Anything
else reads as ``None`` and is shown without a mark, because a wrong label is
worse than no label.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from ..core.log import get_logger

log = get_logger(__name__)

#: A safetensors header is JSON and small. Anything claiming more than this is
#: not a header we want to read into memory, whatever it is.
MAX_HEADER_BYTES = 100 * 1024 * 1024


def read_header(path: Path | str) -> dict[str, Any] | None:
    """The safetensors index of *path*, or ``None`` if it has none to read.

    Every failure -- a ``.ckpt``, a truncated file, a header that is not JSON,
    a length that cannot be true -- comes back as ``None``: this is a nicety
    on top of the listing and must never be the reason a listing fails.
    """
    path = Path(path)
    if path.suffix.lower() != ".safetensors":
        return None
    try:
        with path.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                return None
            length = int.from_bytes(raw, "little")
            if length <= 0 or length > MAX_HEADER_BYTES:
                return None
            blob = handle.read(length)
            if len(blob) != length:
                return None
        header = json.loads(blob)
    except Exception:
        return None
    return header if isinstance(header, dict) else None


def _is_anima(keys: list[str]) -> bool:
    """Anima carries the adapter that feeds its LLM text encoder into the UNet."""
    if any("llm_adapter." in key for key in keys):
        return True
    return False


def _is_vpred(keys: list[str], metadata: dict[str, Any]) -> bool:
    """A v-prediction model, by the tensor NoobAI ships or by modelspec."""
    if "v_pred" in keys:
        return True
    declared = str(metadata.get("modelspec.prediction_type", "")).strip().lower()
    # "epsilon" contains no "v"; "v", "v_prediction" and "v-prediction" do.
    return bool(declared) and declared != "epsilon" and "v" in declared


def _is_sdxl(keys: list[str]) -> bool:
    """SDXL, by its second text encoder or by the size/crop conditioning."""
    if any(key.startswith("conditioner.embedders.1.") for key in keys):
        return True
    return "model.diffusion_model.label_emb.0.0.weight" in keys


def _classify(header: dict[str, Any]) -> str | None:
    keys = [key for key in header if key != "__metadata__"]
    metadata = header.get("__metadata__")
    if not isinstance(metadata, dict):
        metadata = {}

    # Anima first: it is a family of its own and nothing else about it matters.
    if _is_anima(keys):
        return "anima"
    if _is_sdxl(keys):
        return "sdxl-vpred" if _is_vpred(keys, metadata) else "sdxl"
    # A v-pred model that is not SDXL is some other family; leave it unmarked
    # rather than guess at what "v-pred" alone would mean to the user.
    return None


# ---------------------------------------------------------------------------
# the cache
#
# In memory only, keyed on the file's identity rather than its name, so a file
# swapped in place is read again. No disk cache: a header read is one seek and
# a few hundred kilobytes, which is not worth a file of its own.
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_cache: dict[tuple[str, int, int], str | None] = {}


def base_type(path: Path | str) -> str | None:
    """``"anima"``, ``"sdxl-vpred"``, ``"sdxl"`` or ``None`` for *path*."""
    path = Path(path)
    try:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return None

    with _lock:
        if key in _cache:
            return _cache[key]

    header = read_header(path)
    found = _classify(header) if header is not None else None

    with _lock:
        _cache[key] = found
    return found


def forget() -> None:
    """Drop everything read so far. For tests and for a folder rescan."""
    with _lock:
        _cache.clear()
