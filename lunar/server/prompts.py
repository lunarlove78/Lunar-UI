"""Saved prompts: named pieces of prompt text, kept for pasting back in.

One small JSON file, ``config/saved-prompts.json``, holding a list of
``{"name": ..., "text": ...}`` in the order they were saved. A list rather than
a mapping so the order survives every round trip, and a file of its own rather
than a settings key so a few hundred long prompts never bloat ``user.yaml``.

The browser owns the contents; what is enforced here is the name, the size and
the count, so a stray request cannot make the server write forever.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from ..core import paths

#: the longest a name may be, the longest a prompt may be, and how many fit
MAX_NAME = 80
MAX_TEXT = 20_000
MAX_PROMPTS = 500

_lock = threading.Lock()


def store_file() -> Path:
    return paths.CONFIG_DIR / "saved-prompts.json"


def clean_name(name: str) -> str:
    clean = " ".join((name or "").split())
    if not clean:
        raise ValueError("a saved prompt needs a name")
    if len(clean) > MAX_NAME:
        raise ValueError(f"a name can be at most {MAX_NAME} characters")
    return clean


def clean_text(text: str) -> str:
    clean = (text or "").strip()
    if not clean:
        raise ValueError("there is no prompt to save")
    if len(clean) > MAX_TEXT:
        raise ValueError(f"a prompt can be at most {MAX_TEXT} characters")
    return clean


def read() -> list[dict[str, str]]:
    """Every saved prompt, oldest first. A missing or broken file is no prompts."""
    try:
        raw = json.loads(store_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("prompts") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        name, text = item.get("name"), item.get("text")
        if not isinstance(name, str) or not isinstance(text, str):
            continue
        name = " ".join(name.split())
        if not name or not text.strip() or name.lower() in seen:
            continue
        seen.add(name.lower())
        out.append({"name": name, "text": text})
    return out


def _write(items: list[dict[str, str]]) -> None:
    target = store_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the file and swapped in, so a crash mid-write leaves the
    # old list rather than half of a new one.
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(
        json.dumps({"prompts": items}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    os.replace(temp, target)


def save(name: str, text: str) -> list[dict[str, str]]:
    """Add a prompt, or overwrite the one with the same name (any case)."""
    clean = clean_name(name)
    body = clean_text(text)
    with _lock:
        items = read()
        for item in items:
            if item["name"].lower() == clean.lower():
                item["name"] = clean
                item["text"] = body
                break
        else:
            if len(items) >= MAX_PROMPTS:
                raise ValueError(f"there is room for {MAX_PROMPTS} saved prompts")
            items.append({"name": clean, "text": body})
        _write(items)
        return items


def delete(name: str) -> list[dict[str, str]]:
    """Drop one prompt by name. Raises KeyError when there is no such prompt."""
    wanted = " ".join((name or "").split()).lower()
    with _lock:
        items = read()
        kept = [item for item in items if item["name"].lower() != wanted]
        if len(kept) == len(items):
            raise KeyError(name)
        _write(kept)
        return kept


def state() -> dict[str, Any]:
    return {"prompts": read()}
