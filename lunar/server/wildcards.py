"""Wildcards: named word lists that ``__Name__`` in a prompt draws from.

One small JSON file, ``config/wildcards.json``, holding a list of
``{"name": ..., "words": [...]}`` in the order they were added, each with an
optional ``"seed"``: absent (or null) means the card draws from the image seed,
a number means it draws the same words on every image. A file written before
seeds existed loads unchanged, and a random card is stored without the key. The browser
sends the whole list back on every change; what is checked here is the name
(letters, digits and underscores, no two the same in any case), the words and
the sizes, so a stray request cannot make the server write forever.

The engine never takes the lists from the browser: the server reads this file
when it builds a job (:func:`lists`) and hands the words to the worker.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from ..core import paths

#: the longest a name may be, the most words in one list, the longest word,
#: and how many wildcards fit
MAX_NAME = 64
#: the largest card seed: what a browser number holds exactly
MAX_SEED = 2**53 - 1
MAX_WORDS = 500
MAX_WORD = 500
MAX_WILDCARDS = 300

NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")

_lock = threading.Lock()


def store_file() -> Path:
    return paths.CONFIG_DIR / "wildcards.json"


def clean_name(name: Any) -> str:
    clean = str(name or "").strip()
    if not clean:
        raise ValueError("a wildcard needs a name")
    if len(clean) > MAX_NAME:
        raise ValueError(f"a name can be at most {MAX_NAME} characters")
    if not NAME_PATTERN.match(clean):
        raise ValueError(
            f"{clean!r} is not a usable name: use only letters, digits and _"
        )
    return clean


def clean_words(words: Any, name: str = "") -> list[str]:
    if isinstance(words, str):
        words = words.split(",")
    if not isinstance(words, list):
        raise ValueError(f"the words for {name or 'a wildcard'} must be a list")
    out: list[str] = []
    for word in words:
        clean = " ".join(str(word or "").split())
        if not clean:
            continue
        if len(clean) > MAX_WORD:
            raise ValueError(f"a word can be at most {MAX_WORD} characters")
        out.append(clean)
    if not out:
        raise ValueError(f"{name or 'a wildcard'} needs at least one word")
    if len(out) > MAX_WORDS:
        raise ValueError(f"a wildcard can hold at most {MAX_WORDS} words")
    return out


def clean_seed(seed: Any, name: str = "") -> int | None:
    """A card's seed: None (random) for absent, null, blank or -1."""
    if seed is None or seed == "" or isinstance(seed, bool):
        if isinstance(seed, bool):
            raise ValueError(f"the seed for {name or 'a wildcard'} must be a whole number")
        return None
    if isinstance(seed, float):
        if not seed.is_integer():
            raise ValueError(f"the seed for {name or 'a wildcard'} must be a whole number")
        seed = int(seed)
    try:
        value = int(str(seed).strip())
    except (TypeError, ValueError):
        raise ValueError(f"the seed for {name or 'a wildcard'} must be a whole number")
    if value == -1:
        return None
    if value < 0 or value > MAX_SEED:
        raise ValueError(f"a seed runs from 0 to {MAX_SEED}, or blank for random")
    return value


def _entry(name: str, words: list[str], seed: int | None) -> dict[str, Any]:
    """One stored card; a random one carries no seed key at all."""
    entry: dict[str, Any] = {"name": name, "words": words}
    if seed is not None:
        entry["seed"] = seed
    return entry


def validate(items: Any) -> list[dict[str, Any]]:
    """The cleaned list, or ValueError naming the first problem."""
    if not isinstance(items, list):
        raise ValueError("wildcards must be a list")
    if len(items) > MAX_WILDCARDS:
        raise ValueError(f"there is room for {MAX_WILDCARDS} wildcards")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each wildcard needs a name and words")
        name = clean_name(item.get("name"))
        if name.casefold() in seen:
            raise ValueError(f"there is already a wildcard called {name}")
        seen.add(name.casefold())
        words = clean_words(item.get("words"), name)
        out.append(_entry(name, words, clean_seed(item.get("seed"), name)))
    return out


def read() -> list[dict[str, Any]]:
    """Every wildcard, oldest first. A missing or broken file is none at all;
    a bad entry in an otherwise good file is skipped rather than fatal."""
    try:
        raw = json.loads(store_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("wildcards") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            name = clean_name(item.get("name"))
            words = clean_words(item.get("words"), name)
        except ValueError:
            continue
        try:
            seed = clean_seed(item.get("seed"), name)
        except ValueError:
            seed = None  # a bad seed is only lost, not the whole card
        if name.casefold() in seen:
            continue
        seen.add(name.casefold())
        out.append(_entry(name, words, seed))
    return out


def _write(items: list[dict[str, Any]]) -> None:
    target = store_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the file and swapped in, so a crash mid-write leaves the
    # old list rather than half of a new one.
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(
        json.dumps({"wildcards": items}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(temp, target)


def replace(items: Any) -> list[dict[str, Any]]:
    """Store *items* as the whole list. Raises ValueError and writes nothing
    when any entry is bad."""
    clean = validate(items)
    with _lock:
        _write(clean)
    return clean


def lists() -> dict[str, Any]:
    """What a job carries to the engine: name to its words for a random card,
    name to ``{"words": [...], "seed": n}`` for a card with its own seed
    (both shapes are read by :mod:`lunar.engine.wildcards`)."""
    out: dict[str, Any] = {}
    for item in read():
        if item.get("seed") is None:
            out[item["name"]] = list(item["words"])
        else:
            out[item["name"]] = {"words": list(item["words"]), "seed": item["seed"]}
    return out


def state() -> dict[str, Any]:
    return {"wildcards": read()}
