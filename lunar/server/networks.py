"""Extra networks: the LoRA, embedding and checkpoint cards.

Everything here is filesystem work -- names, sizes, preview images and the
little sidecar JSON A1111 writes next to a model -- so it runs in the server
process and never wakes the worker. Nothing in this module imports torch.

Names are produced exactly the way ``lunar.engine.models.scan`` produces them
(relative to the kind's folder, forward slashes, extension kept), so a card's
``name`` can be handed straight back to ``POST /api/checkpoint``.
"""

from __future__ import annotations

import json
import struct
import threading
from pathlib import Path
from typing import Any

from ..core.log import get_logger
from ..core.settings import get_settings
from ..engine.models import MODEL_SUFFIXES, folder as kind_folder, folders as kind_folders

log = get_logger(__name__)

#: the kinds the UI has a tab for
KINDS = ("lora", "embeddings", "checkpoints")

PREVIEW_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")

PREVIEW_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

#: A1111's user-metadata keys, and the snake_case aliases other tools write.
_USER_META_KEYS: dict[str, tuple[str, ...]] = {
    "activation_text": ("activation text", "activation_text"),
    "preferred_weight": ("preferred weight", "preferred_weight"),
    "negative_text": ("negative text", "negative_text"),
    "description": ("description", "notes"),
}

#: a safetensors header larger than this is not a header we want to read
MAX_HEADER_BYTES = 64 * 1024 * 1024


class NetworkError(ValueError):
    """A path that does not resolve inside its model folder."""


def folder(kind: str) -> Path:
    if kind not in KINDS:
        raise KeyError(kind)
    return kind_folder(kind)


def folders(kind: str) -> list[Path]:
    """Every folder of *kind*, the per-type one first."""
    if kind not in KINDS:
        raise KeyError(kind)
    return kind_folders(kind)


def default_multiplier() -> float:
    return get_settings().get_float("ui.extra_networks_default_multiplier", 1.0)


# ---------------------------------------------------------------------------
# path safety
# ---------------------------------------------------------------------------
def resolve_inside(kind: str, rel_path: str) -> Path:
    """Resolve *rel_path* under the kind's folder, or refuse it.

    Anything that climbs out -- ``..``, an absolute path, a drive letter, a
    symlink pointing elsewhere -- raises :class:`NetworkError`. Every folder
    of the kind is tried in turn, and each one gets the same check against
    its own root; the first that really holds the file wins.
    """
    text = (rel_path or "").strip().replace("\\", "/")
    if not text:
        raise NetworkError("empty path")
    if text.startswith("/") or Path(text).is_absolute():
        raise NetworkError(f"{rel_path!r} is not relative")

    first: Path | None = None
    for base in folders(kind):
        root = base.resolve()
        try:
            candidate = (root / text).resolve()
            candidate.relative_to(root)
        except (OSError, ValueError):
            continue
        if candidate.exists():
            return candidate
        if first is None:
            first = candidate
    if first is None:
        raise NetworkError(f"{rel_path!r} escapes the {kind} folder")
    return first


# ---------------------------------------------------------------------------
# listing
# ---------------------------------------------------------------------------
def _preview_for(path: Path) -> Path | None:
    """``<stem>.preview.png`` first, then plain ``<stem>.png``."""
    for suffix in PREVIEW_SUFFIXES:
        candidate = path.with_suffix(f".preview{suffix}")
        if candidate.is_file():
            return candidate
    for suffix in PREVIEW_SUFFIXES:
        candidate = path.with_suffix(suffix)
        if candidate.is_file() and candidate != path:
            return candidate
    return None


def user_metadata(path: Path) -> dict[str, Any]:
    """The sibling ``<stem>.json``, normalised. Missing keys get defaults.

    ``preferred_weight`` is null when the sidecar does not set one, rather
    than the default multiplier: the card has to be able to tell a weight this
    file actually asked for from the one the user's own default would supply.
    """
    out: dict[str, Any] = {
        "activation_text": "",
        "preferred_weight": None,
        "negative_text": "",
        "description": "",
    }
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return out
    try:
        data = json.loads(sidecar.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("%s is not readable JSON: %s", sidecar.name, exc)
        return out
    if not isinstance(data, dict):
        return out

    for field, aliases in _USER_META_KEYS.items():
        for alias in aliases:
            if alias in data and data[alias] not in (None, ""):
                out[field] = data[alias]
                break

    # A1111 writes the family it guessed as "sd version"; kept aside for
    # :func:`base_model`, not shown as a field of its own.
    version = data.get("sd version") or data.get("base_model") or data.get("baseModel")
    if isinstance(version, str) and version.strip() and version.strip().lower() != "unknown":
        out["_sd_version"] = version.strip()

    try:
        out["preferred_weight"] = float(out["preferred_weight"])
    except (TypeError, ValueError):
        out["preferred_weight"] = None
    for field in ("activation_text", "negative_text", "description"):
        out[field] = str(out[field] or "")
    return out


def _item(kind: str, root: Path, path: Path) -> dict[str, Any]:
    name = path.relative_to(root).as_posix()
    stat = path.stat()
    preview = _preview_for(path)
    preview_url = None
    if preview is not None:
        rel = preview.relative_to(root).as_posix()
        preview_url = f"/api/networks/{kind}/preview/{rel}"
    subdir = path.parent.relative_to(root).as_posix()
    meta = user_metadata(path)
    told = meta.pop("_sd_version", "")
    return {
        "name": name,
        "stem": path.stem,
        "rel": "" if subdir == "." else subdir,
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "preview": preview_url,
        **meta,
        "base_model": base_model(path, told, kind) if kind in ("lora", "checkpoints") else "",
    }


def listing(kind: str) -> list[dict[str, Any]]:
    """Every model file of *kind*, sorted by name, with its card fields."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for base in folders(kind):
        if not base.is_dir():
            continue
        root = base.resolve()
        for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
            if not path.is_file() or path.suffix.lower() not in MODEL_SUFFIXES:
                continue
            try:
                item = _item(kind, root, path)
            except OSError as exc:  # pragma: no cover - vanished mid-scan
                log.warning("skipping %s: %s", path, exc)
                continue
            # the per-type folder comes first, so it keeps a duplicate name
            if item["name"].lower() in seen:
                continue
            seen.add(item["name"].lower())
            items.append(item)
    items.sort(key=lambda entry: entry["name"].lower())
    return items


# ---------------------------------------------------------------------------
# base model
#
# Which family a LoRA was trained for, so the cards can be sorted by it. The
# answer is looked for where the tools that made or fetched the file left it:
# the sidecar A1111 writes, the ``.civitai.info`` the Civitai helpers write,
# then the training metadata in the safetensors header. The header can run to
# a megabyte of tag counts, so each file is read once per size and date.
# ---------------------------------------------------------------------------
_FAMILIES: tuple[tuple[str, str], ...] = (
    # most specific first: a Pony or Illustrious LoRA is also an SDXL one
    ("pony", "Pony"),
    ("illustrious", "Illustrious"),
    ("noob", "NoobAI"),
    ("flux", "Flux"),
    ("sd3", "SD 3"),
    ("sd_3", "SD 3"),
    ("stable-diffusion-3", "SD 3"),
    ("xl", "SDXL"),
    ("sd_v2", "SD 2"),
    ("sd2", "SD 2"),
    ("stable-diffusion-v2", "SD 2"),
    ("sd_v1", "SD 1.5"),
    ("sd1", "SD 1.5"),
    ("sd 1", "SD 1.5"),
    ("stable-diffusion-v1", "SD 1.5"),
)

_base_cache: dict[str, tuple[float, int, str]] = {}
_base_lock = threading.Lock()


def family(text: str) -> str:
    """A short family name for whatever a tool wrote, or "" when unsure."""
    folded = (text or "").strip().lower()
    if not folded:
        return ""
    for needle, label in _FAMILIES:
        if needle in folded:
            return label
    return ""


def _civitai_base(path: Path) -> str:
    info = path.with_suffix(".civitai.info")
    if not info.is_file():
        return ""
    try:
        data = json.loads(info.read_text("utf-8"))
    except (OSError, ValueError):
        return ""
    value = data.get("baseModel") if isinstance(data, dict) else None
    return value.strip() if isinstance(value, str) else ""


#: a checkpoint with nothing written about it still says what it is by the
#: tensors it holds; one name each that only that family has
_LAYOUTS: tuple[tuple[str, str], ...] = (
    ("double_blocks.", "Flux"),
    ("joint_blocks.", "SD 3"),
    ("conditioner.embedders.1.", "SDXL"),
    ("cond_stage_model.model.", "SD 2"),
    ("cond_stage_model.transformer.", "SD 1.5"),
)


def _layout_base(header: dict[str, Any]) -> str:
    names = [key for key in header if key != "__metadata__"]
    for needle, label in _LAYOUTS:
        if any(needle in name for name in names):
            return label
    return ""


def _header_base(path: Path, kind: str = "lora") -> str:
    try:
        header = safetensors_header(path)
    except (OSError, NetworkError):
        return ""
    meta = header.get("__metadata__")
    meta = meta if isinstance(meta, dict) else {}
    # A checkpoint's own name is usually what it is ("ponyDiffusionV6XL"),
    # and more precise than its header, which mostly says only SDXL.
    named = family(path.stem) if kind == "checkpoints" else ""
    if named:
        return named
    # the checkpoint it was trained on names the family most precisely;
    # kohya's own version field only ever says sd1 or sdxl
    for key in ("ss_sd_model_name", "ss_base_model_version", "modelspec.architecture"):
        found = family(str(meta.get(key) or ""))
        if found:
            return found
    return _layout_base(header) if kind == "checkpoints" else ""


def base_model(path: Path, sidecar: str = "", kind: str = "lora") -> str:
    """The family *path* was trained for: "SDXL", "Pony", "SD 1.5"... or ""."""
    told = _civitai_base(path) or sidecar
    if told:
        return family(told) or told
    try:
        stat = path.stat()
    except OSError:
        return ""
    key = str(path)
    with _base_lock:
        hit = _base_cache.get(key)
    if hit and hit[0] == stat.st_mtime and hit[1] == stat.st_size:
        return hit[2]
    if path.suffix.lower() in (".safetensors", ".sft"):
        found = _header_base(path, kind)
    else:
        found = family(path.stem) if kind == "checkpoints" else ""
    with _base_lock:
        _base_cache[key] = (stat.st_mtime, stat.st_size, found)
    return found


# ---------------------------------------------------------------------------
# safetensors metadata
# ---------------------------------------------------------------------------
def safetensors_metadata(path: Path) -> dict[str, Any]:
    """The ``__metadata__`` header of a safetensors file. No tensors are read."""
    metadata = safetensors_header(path).get("__metadata__")
    return metadata if isinstance(metadata, dict) else {}


def safetensors_header(path: Path) -> dict[str, Any]:
    """The whole JSON header of a safetensors file. No tensors are read.

    The format is: 8 bytes of little-endian header length, then that many
    bytes of JSON. Only those two reads happen here, so this is cheap even
    for a multi-gigabyte file.
    """
    if path.suffix.lower() not in (".safetensors", ".sft"):
        raise NetworkError(f"{path.name} is not a safetensors file")
    with path.open("rb") as handle:
        raw = handle.read(8)
        if len(raw) < 8:
            raise NetworkError(f"{path.name} is truncated")
        (length,) = struct.unpack("<Q", raw)
        if length <= 0 or length > MAX_HEADER_BYTES:
            raise NetworkError(f"{path.name} has an implausible header")
        header = handle.read(length)
    if len(header) < length:
        raise NetworkError(f"{path.name} is truncated")
    try:
        data = json.loads(header.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise NetworkError(f"{path.name} has an unreadable header") from exc
    return data if isinstance(data, dict) else {}
