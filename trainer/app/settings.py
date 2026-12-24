"""A tiny settings file at the project root: ``settings.json``.

It holds the few things that belong to the machine rather than to a run or a
preset. Right now that is one key, ``train_dir``, so a fresh browser tab
starts on the folder you last trained from.

Only keys this module knows about are stored, so nothing from the form can
leak in here. Secrets are rejected by the allowlist, not filtered after the
fact: ``wandb_api_key`` is simply not a settings key.
"""

from __future__ import annotations

import json
from typing import Any

from .paths import ROOT, clean_dir

SETTINGS_PATH = ROOT / "settings.json"

# Everything the file may hold, and what an absent value reads as.
DEFAULTS: dict[str, Any] = {
    "train_dir": "",
}


def read_settings() -> dict[str, Any]:
    out = dict(DEFAULTS)
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return out
    if not isinstance(data, dict):
        return out
    for key in DEFAULTS:
        if key in data and isinstance(data[key], str):
            out[key] = data[key]
    return out


def write_settings(patch: dict[str, Any]) -> dict[str, Any]:
    """Merge ``patch`` into the file and return the whole settings dict."""
    current = read_settings()
    for key, val in (patch or {}).items():
        if key not in DEFAULTS:
            continue
        current[key] = clean_dir(val)
    try:
        SETTINGS_PATH.write_text(
            json.dumps(current, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError:
        # A read-only checkout should not stop a run from starting.
        pass
    return current


def remember_train_dir(train_dir: Any) -> None:
    raw = clean_dir(train_dir)
    if not raw or read_settings().get("train_dir") == raw:
        return
    write_settings({"train_dir": raw})


def current_train_dir() -> str:
    return read_settings().get("train_dir", "")
