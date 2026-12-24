"""Which backends a mode needs, and the one cache that holds them.

The cache is module level and lives in the worker process, so a second batch
over the same folder does not pay the load again. It is emptied by
:func:`unload_all`, which the worker's ``unload`` command calls along with the
generation models -- "Unload All" has to mean all of it.

Thresholds, prompts and operators are read at inference time, so changing one
between runs reuses the loaded weights; only the structural settings (which
checkpoint file, what sequence length) force a reload.
"""

from __future__ import annotations

from typing import Any, Callable

from ..core.log import get_logger
from .base import TagResult
from .schemas import TaggerConfig

log = get_logger(__name__)

#: (backend, device, structural signature) -> the loaded backend
_loaded: dict[tuple[str, str, str], Any] = {}


def _build(name: str, config: TaggerConfig, device: str):
    if name == "furry":
        from .jtp3 import JTP3Backend

        return JTP3Backend(config.furry, device=device)
    if name == "anime":
        from .pixai import PixaiBackend

        return PixaiBackend(config.anime, device=device)
    if name == "taggerine":
        from .taggerine import TaggerineBackend

        return TaggerineBackend(config.taggerine, device=device)
    if name == "caption":
        from .joycaption import JoyCaptionBackend

        return JoyCaptionBackend(config.caption, device=device)
    raise ValueError(f"no tagger backend called {name!r}")


def _signature(name: str, config: TaggerConfig) -> str:
    """What has to change before the weights have to be loaded again."""
    if name == "furry":
        return f"{config.furry.model_file}@{config.furry.max_seqlen}"
    return ""


def _sub_config(name: str, config: TaggerConfig):
    return {
        "furry": config.furry,
        "anime": config.anime,
        "taggerine": config.taggerine,
        "caption": config.caption,
    }[name]


def get(
    name: str,
    config: TaggerConfig,
    device: str,
    log_fn: Callable[[str], None] | None = None,
):
    """The loaded backend for *name*, loading it if this is the first call."""
    key = (name, device, _signature(name, config))
    backend = _loaded.get(key)
    if backend is None:
        backend = _build(name, config, device)
        backend.load(log_fn)
        _loaded[key] = backend
    else:
        # Same weights, possibly different thresholds or prompt.
        backend.config = _sub_config(name, config)
    return backend


def tag_image(
    config: TaggerConfig,
    image,
    device: str,
    log_fn: Callable[[str], None] | None = None,
    with_candidates: bool = False,
) -> TagResult:
    """Run every backend the mode names over one image, in order.

    *with_candidates* asks Taggerine for its low-scoring tags as well, which
    only a preview wants: the form re-counts them as the threshold moves.
    """
    result = TagResult()
    for name in config.backends():
        backend = get(name, config, device, log_fn)
        if with_candidates and name == "taggerine":
            result = result.merge(backend.tag_one(image, with_candidates=True))
        else:
            result = result.merge(backend.tag_one(image))
    return result


def loaded_names() -> list[str]:
    return sorted({key[0] for key in _loaded})


def unload_all() -> int:
    """Drop every loaded tagger. Returns how many there were."""
    count = len(_loaded)
    for backend in list(_loaded.values()):
        try:
            backend.unload()
        except Exception:  # pragma: no cover - an unload is never worth failing on
            log.warning("a tagger backend failed to unload", exc_info=True)
    _loaded.clear()
    if count:
        log.info("unloaded %s tagger backend(s)", count)
    return count
