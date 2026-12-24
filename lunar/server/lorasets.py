"""LoRA sets: a named group of LoRAs and their weights, put back in one click.

One small JSON file, ``config/lora-sets.json``, holding a list of
``{"name": ..., "loras": [{"name", "stem", "weight", ...}]}`` in the order the
sets were saved. The same shape as the saved prompts beside it, for the same
reasons: a list so the order survives, a file of its own so ``user.yaml`` never
carries it.

Each LoRA is kept the way the bar above the sub-tabs holds it -- the server's
own file name, the stem the tag is written with, the weight, and the
activation and negative text its card added -- so choosing a set puts back
exactly what was there when it was saved.
"""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from ..core import paths

#: the longest a name may be, how many LoRAs a set holds, how many sets fit
MAX_NAME = 80
MAX_LORAS = 40
MAX_SETS = 300
#: the longest file name or text a LoRA entry may carry
MAX_FIELD = 4000
#: the weights the bar itself allows
MIN_WEIGHT = -5.0
MAX_WEIGHT = 5.0

_lock = threading.Lock()


def store_file() -> Path:
    return paths.CONFIG_DIR / "lora-sets.json"


def clean_name(name: str) -> str:
    clean = " ".join((name or "").split())
    if not clean:
        raise ValueError("a LoRA set needs a name")
    if len(clean) > MAX_NAME:
        raise ValueError(f"a name can be at most {MAX_NAME} characters")
    return clean


def _text(value: Any, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text")
    if len(value) > MAX_FIELD:
        raise ValueError(f"{field} is too long")
    return value


def clean_lora(raw: Any) -> dict[str, Any]:
    """One entry, checked. Raises ValueError on anything malformed."""
    if not isinstance(raw, dict):
        raise ValueError("each LoRA must be an object")
    name = _text(raw.get("name"), "name").strip()
    if not name:
        raise ValueError("each LoRA needs a file name")
    stem = _text(raw.get("stem"), "stem").strip() or Path(name).stem
    weight = raw.get("weight")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(f"{stem} needs a numeric weight")
    weight = float(weight)
    if not math.isfinite(weight) or not MIN_WEIGHT <= weight <= MAX_WEIGHT:
        raise ValueError(f"{stem}'s weight must be between {MIN_WEIGHT:g} and {MAX_WEIGHT:g}")
    out: dict[str, Any] = {"name": name, "stem": stem, "weight": weight}
    for key in ("activation", "negative"):
        text = _text(raw.get(key), key).strip()
        if text:
            out[key] = text
    return out


def clean_loras(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("there are no LoRAs to save")
    if len(raw) > MAX_LORAS:
        raise ValueError(f"a set can hold at most {MAX_LORAS} LoRAs")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        entry = clean_lora(item)
        if entry["name"].lower() in seen:
            continue
        seen.add(entry["name"].lower())
        out.append(entry)
    return out


def read() -> list[dict[str, Any]]:
    """Every saved set, oldest first. A missing or broken file is no sets."""
    try:
        raw = json.loads(store_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("sets") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        name = " ".join(item["name"].split())
        if not name or name.lower() in seen:
            continue
        try:
            loras = clean_loras(item.get("loras"))
        except ValueError:
            continue
        seen.add(name.lower())
        out.append({"name": name, "loras": loras})
    return out


def _write(items: list[dict[str, Any]]) -> None:
    target = store_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the file and swapped in, so a crash mid-write leaves the
    # old list rather than half of a new one.
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps({"sets": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, target)


def save(name: str, loras: Any) -> list[dict[str, Any]]:
    """Add a set, or overwrite the one with the same name (any case)."""
    clean = clean_name(name)
    body = clean_loras(loras)
    with _lock:
        items = read()
        for item in items:
            if item["name"].lower() == clean.lower():
                item["name"] = clean
                item["loras"] = body
                break
        else:
            if len(items) >= MAX_SETS:
                raise ValueError(f"there is room for {MAX_SETS} LoRA sets")
            items.append({"name": clean, "loras": body})
        _write(items)
        return items


def delete(name: str) -> list[dict[str, Any]]:
    """Drop one set by name. Raises KeyError when there is no such set."""
    wanted = " ".join((name or "").split()).lower()
    with _lock:
        items = read()
        kept = [item for item in items if item["name"].lower() != wanted]
        if len(kept) == len(items):
            raise KeyError(name)
        _write(kept)
        return kept


def state() -> dict[str, Any]:
    return {"sets": read()}
