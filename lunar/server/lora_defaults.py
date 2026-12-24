"""LoRA default weights: the weight a LoRA goes in the bar with.

One small JSON file, ``config/lora-defaults.json``, holding a mapping from the
folded file stem to a weight. It is the user's own preference and lives beside
the other config files; the LoRA folder's sidecar ``.json`` files are never
written, since those belong to the model and are shared with other tools.

Keys are the stem with any folder and model extension dropped, lower-cased, the
same identity the bar uses for a LoRA tag, so ``style/Foo.safetensors`` and
``foo`` share one default.
"""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from ..core import paths

#: the weights the bar itself allows, and how many defaults fit
MIN_WEIGHT = -5.0
MAX_WEIGHT = 5.0
MAX_ENTRIES = 5000
MAX_KEY = 300

_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth", ".sft", ".bin")

_lock = threading.Lock()


def store_file() -> Path:
    return paths.CONFIG_DIR / "lora-defaults.json"


def clean_key(name: str) -> str:
    """The folded stem of a LoRA name, or ValueError when nothing is left."""
    base = (name or "").strip().replace("\\", "/").split("/")[-1].strip()
    lowered = base.lower()
    for suffix in _SUFFIXES:
        if lowered.endswith(suffix) and len(base) > len(suffix):
            base = base[: -len(suffix)].strip()
            break
    key = (base or "").lower()
    if not key:
        raise ValueError("a LoRA default needs a file name")
    if len(key) > MAX_KEY:
        raise ValueError(f"a name can be at most {MAX_KEY} characters")
    return key


def clean_weight(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("the weight must be a number")
    weight = float(value)
    if not math.isfinite(weight) or not MIN_WEIGHT <= weight <= MAX_WEIGHT:
        raise ValueError(f"the weight must be between {MIN_WEIGHT:g} and {MAX_WEIGHT:g}")
    return round(weight, 4)


def read() -> dict[str, float]:
    """Every default. A missing or broken file is no defaults."""
    try:
        raw = json.loads(store_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    items = raw.get("defaults") if isinstance(raw, dict) else None
    if not isinstance(items, dict):
        return {}
    out: dict[str, float] = {}
    for key, value in items.items():
        if not isinstance(key, str) or not key.strip():
            continue
        try:
            out[key.strip().lower()] = clean_weight(value)
        except ValueError:
            continue
    return out


def _write(items: dict[str, float]) -> None:
    target = store_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the file and swapped in, so a crash mid-write leaves the
    # old mapping rather than half of a new one.
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(
        json.dumps({"defaults": items}, ensure_ascii=False, indent=1, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temp, target)


def set_default(name: str, weight: Any) -> dict[str, float]:
    """Store a default, or remove it when ``weight`` is None."""
    key = clean_key(name)
    with _lock:
        items = read()
        if weight is None:
            items.pop(key, None)
        else:
            value = clean_weight(weight)
            if key not in items and len(items) >= MAX_ENTRIES:
                raise ValueError(f"there is room for {MAX_ENTRIES} LoRA defaults")
            items[key] = value
        _write(items)
        return items


def state() -> dict[str, Any]:
    return {"defaults": read()}
