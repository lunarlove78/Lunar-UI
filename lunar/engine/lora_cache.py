"""Job-scoped LoRA state: full-path LoRAs and preloaded state dicts.

Two things live here, and both only for the length of one X/Y/Z job:

* **overrides** -- a ``<lora:NAME>`` tag can only carry a name (a Windows
  path has a colon in it, which the tag syntax reads as a weight), so a LoRA
  given to the plot by full path is put in the prompt under a short alias and
  the alias is mapped back to its file here. :func:`models.apply_loras` asks
  :func:`override_path` before it looks a name up in the LoRA folders.
* **the preload cache** -- the Validation tab runs every seed of one LoRA,
  then the next, and with ``preload`` on each file is read once at job start
  instead of once per patch. ``ram`` keeps the tensors on the CPU; ``vram``
  moves as many as fit under the VRAM cap onto the card and keeps the rest in
  RAM.

With nothing set (every normal txt2img job and every normal X/Y plot) both
are empty and :func:`state_dict` reads the file exactly as before.
:func:`clear` empties both; the worker calls it in a ``finally`` so a failed
or interrupted job gives the memory back too.
"""

from __future__ import annotations

import gc
import sys
import threading
from pathlib import Path
from typing import Any, Iterable

from ..core.log import get_logger

log = get_logger(__name__)

PRELOAD_MODES = ("off", "ram", "vram")

GB = 1024**3

#: VRAM left free after a preload, on top of what the job's own sampling is
#: estimated to need. The estimate is rough and the allocator wants slack.
VRAM_MARGIN = 2 * GB

#: system RAM a preload always leaves free, for the job and everything else
#: on the machine. A file that would cut into it is read from disk instead.
RAM_MARGIN = 4 * GB

_lock = threading.RLock()
#: alias (casefolded) -> the file it stands for
_overrides: dict[str, Path] = {}
#: path + mtime + size -> state dict
_cache: dict[str, dict[str, Any]] = {}
#: True while some cached tensors sit on the card
_on_device = False


# ---------------------------------------------------------------------------
# overrides
# ---------------------------------------------------------------------------
def set_overrides(mapping: dict[str, Any] | None) -> None:
    """Map each alias to its file for the job that is about to run."""
    with _lock:
        _overrides.clear()
        for name, path in (mapping or {}).items():
            _overrides[str(name).strip().casefold()] = Path(path)


def override_path(name: str) -> Path | None:
    """The file *name* stands for in this job, or None for a normal name."""
    if not _overrides:
        return None
    with _lock:
        return _overrides.get(str(name or "").strip().casefold())


def sources(names: Iterable[str]) -> tuple:
    """``(name, path)`` for each of *names* that is an override, in order.

    Empty outside a job that uses full-path LoRAs, so the "same set, nothing
    to do" check in apply_loras is unchanged for everything else.
    """
    if not _overrides:
        return ()
    out = []
    for name in names:
        path = override_path(name)
        if path is not None:
            out.append((name, str(path)))
    return tuple(out)


# ---------------------------------------------------------------------------
# the cache
# ---------------------------------------------------------------------------
def _key(path: Path) -> str:
    stat = path.stat()
    return f"{str(path.resolve()).casefold()}|{stat.st_mtime_ns}|{stat.st_size}"


def _read(path: Path) -> dict[str, Any]:
    """The state dict of one LoRA file, read off disk (today's read)."""
    import comfy.utils

    return comfy.utils.load_torch_file(str(path), safe_load=True)


def state_dict(path: Path) -> dict[str, Any]:
    """The LoRA at *path*: from the job's cache when it is there, else disk."""
    if not _cache:
        return _read(path)
    try:
        key = _key(Path(path))
    except OSError:
        return _read(path)
    with _lock:
        hit = _cache.get(key)
    if hit is None:
        return _read(path)
    # A shallow copy, so nothing done to the dict by a caller reaches the
    # next cell; the tensors themselves are shared.
    return dict(hit)


def cached_count() -> int:
    return len(_cache)


def _nbytes(sd: dict[str, Any]) -> int:
    total = 0
    for value in sd.values():
        try:
            total += int(value.numel()) * int(value.element_size())
        except Exception:
            continue
    return total


def _device() -> Any:
    """The card the model runs on, or None when there is no CUDA device."""
    try:
        import comfy.model_management as mm

        device = mm.get_torch_device()
    except Exception:  # pragma: no cover - no comfy
        return None
    return device if getattr(device, "type", "") == "cuda" else None


def _vram_budget(reserve: int = 0) -> int:
    """Bytes the preload may put on the card: free under the cap, less slack."""
    from . import vram

    return max(0, int(vram.free_vram()) - VRAM_MARGIN - max(0, int(reserve)))


def _ram_available() -> int:
    """Free system RAM in bytes, or 0 when it cannot be read (no limit then)."""
    from .models import free_ram

    return free_ram()


def _move(sd: dict[str, Any], device: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in sd.items():
        mover = getattr(value, "to", None)
        out[name] = mover(device) if callable(mover) else value
    return out


def preload(paths: Iterable[Path], mode: str, reserve: int = 0) -> str | None:
    """Read every file in *paths* once, onto the CPU or the card.

    Returns a note for the job result when something did not go as asked
    (no GPU, or not every LoRA fit in VRAM), else None. A file that cannot
    be read is left out and logged; the cell that uses it then reads it from
    disk and fails the same way it always has.
    """
    global _on_device
    if mode not in ("ram", "vram"):
        return None

    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        try:
            key = _key(Path(path))
        except OSError:
            log.warning("preload: %s is missing, skipped", path)
            continue
        if key in seen:
            continue
        seen.add(key)
        unique.append(Path(path))

    device = _device() if mode == "vram" and unique else None
    budget = _vram_budget(reserve) if device is not None else 0
    used = 0
    missed = 0
    low_ram = 0
    loaded: list[tuple[str, dict[str, Any]]] = []
    # One file at a time, each moved to the card before the next is read, so
    # RAM only ever holds what stays in RAM plus the file in hand.
    for path in unique:
        try:
            key = _key(path)
            size = path.stat().st_size
        except OSError:
            continue
        free = _ram_available()
        if free and size + RAM_MARGIN > free:
            # Not cached: the cell reads it from disk, as with preload off.
            low_ram += 1
            continue
        try:
            sd = _read(path)
        except Exception:
            log.exception("preload: %s could not be read", path)
            continue
        if device is not None:
            nbytes = _nbytes(sd)
            if used + nbytes <= budget:
                sd = _move(sd, device)
                used += nbytes
                with _lock:
                    _on_device = True
            else:
                missed += 1
        loaded.append((key, sd))

    notes: list[str] = []
    if mode == "vram" and loaded and device is None:
        notes.append("No GPU: LoRAs kept in RAM")
    if missed:
        notes.append(f"{missed} of {len(loaded)} LoRAs did not fit in VRAM, kept in RAM")
    if low_ram:
        notes.append(f"{low_ram} of {len(unique)} LoRAs not preloaded: low RAM, read from disk")
    note = "; ".join(notes) or None

    with _lock:
        for key, sd in loaded:
            _cache[key] = sd
    log.info("preload (%s): %d LoRA file(s) cached", mode, len(loaded))
    return note


def clear() -> None:
    """Forget the job: overrides, cached tensors, and the VRAM they held."""
    global _on_device
    with _lock:
        had_device = _on_device
        _cache.clear()
        _overrides.clear()
        _on_device = False
    if not had_device:
        return
    gc.collect()
    if "torch" not in sys.modules:  # pragma: no cover - nothing on a card then
        return
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache(force=True)
    except Exception:  # pragma: no cover - never fail a job over a cleanup
        log.debug("could not empty the VRAM cache", exc_info=True)
