"""Save as template: a copy of one indexed picture in Lunar's own folder.

The copy keeps the picture's bytes, so its metadata travels with it, and brings
the ``.txt`` beside it along. The original is only ever read.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def _free_name(folder: Path, name: str) -> Path:
    """``name``, then ``name_1``, ... the first whose image and .txt are free."""
    wanted = Path(name)
    target = folder / wanted.name
    n = 0
    while target.exists() or target.with_suffix(".txt").exists():
        n += 1
        target = folder / f"{wanted.stem}_{n}{wanted.suffix}"
    return target


def save(source: Path, folder: Path) -> Path:
    """Copy *source* and its caption into *folder*. Returns the copy."""
    source = Path(source)
    if source.resolve().is_relative_to(folder.resolve()):
        raise ValueError("That image is already a template")
    folder.mkdir(parents=True, exist_ok=True)
    target = _free_name(folder, source.name)
    caption = source.with_suffix(".txt")
    if caption.is_file():
        shutil.copyfile(caption, target.with_suffix(".txt"))
    # A fresh mtime, not copy2's: a new template belongs on top of "Newest".
    shutil.copyfile(source, target)
    return target
