"""The Validation tab's LoRA folder scan.

Any folder on the machine, not only the configured LoRA folders: the point of
the tab is to compare a training run's checkpoints where the trainer wrote
them. That is why the route that calls this is localhost only.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

#: what counts as a LoRA file in a scanned folder
LORA_SUFFIXES = (".safetensors", ".pt", ".ckpt")

#: the most files one scan returns. A training folder holds tens; this only
#: keeps a mistyped drive root from sending a listing the page cannot draw.
MAX_ENTRIES = 2000


class FolderError(ValueError):
    """The folder is missing or not a directory."""


def scan_folder(folder: str) -> dict[str, Any]:
    """Every LoRA file under *folder*, subfolders included, sorted by name.

    ``name`` is the path relative to the folder without its extension, with
    ``/`` separators; ``path`` is absolute, which is what the job is given.
    """
    text = (folder or "").strip()
    if not text:
        raise FolderError("no folder given")
    raw = Path(text)
    if not raw.is_absolute():
        raise FolderError(f"{text!r} is not an absolute path")
    try:
        root = raw.resolve()
    except OSError as exc:
        raise FolderError(f"{text!r} cannot be read") from exc
    if not root.is_dir():
        raise FolderError(f"{text!r} is not a folder")

    found: list[dict[str, Any]] = []
    for current, dirs, files in os.walk(root):
        dirs.sort(key=str.lower)
        for filename in files:
            if os.path.splitext(filename)[1].lower() not in LORA_SUFFIXES:
                continue
            path = Path(current) / filename
            try:
                stat = path.stat()
            except OSError:  # pragma: no cover - vanished mid-scan
                continue
            relative = path.relative_to(root).with_suffix("").as_posix()
            found.append(
                {
                    "name": relative,
                    "path": str(path),
                    "size": int(stat.st_size),
                    "mtime": float(stat.st_mtime),
                }
            )
    found.sort(key=lambda entry: entry["name"].lower())
    return {"folder": str(root), "loras": found[:MAX_ENTRIES]}
