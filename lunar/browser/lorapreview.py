"""A stand-in preview for a LoRA that has no preview image of its own.

The Image Browser's index already knows every picture's prompt, so a LoRA with
no ``<stem>.preview.png`` beside it can borrow one: the newest indexed picture
that was made with that LoRA *and no other*. A picture that mixes three LoRAs
shows none of them clearly, which is why only single-LoRA pictures count.

Pure text work: the index hands over rows, newest first, and this decides
which picture stands for which LoRA.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

#: ``<lora:name:0.8>`` and the LyCORIS spelling of the same thing
_TAG = re.compile(r"<(?:lora|lyco):([^:>]+)", re.IGNORECASE)
#: the infotext's own record: ``Lora hashes: "name: abc123, other: def456"``
_HASHES = re.compile(r"Lora hashes:\s*\"([^\"]*)\"", re.IGNORECASE)
_SUFFIXES = (".safetensors", ".ckpt", ".pt")


def key(name: str) -> str:
    """What two spellings of one LoRA share: the file stem, lower case."""
    text = name.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in _SUFFIXES:
        if text.endswith(suffix):
            return text[: -len(suffix)]
    return text


def names_in(text: str | None) -> set[str]:
    """Every LoRA a picture's metadata says it used."""
    if not text:
        return set()
    found = {key(match) for match in _TAG.findall(text)}
    for group in _HASHES.findall(text):
        for entry in group.split(","):
            name = entry.split(":", 1)[0]
            if name.strip():
                found.add(key(name))
    found.discard("")
    return found


def latest_single(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Map each LoRA to the first row that used it alone.

    *rows* must already be newest first, so the first one found is the latest.
    """
    picked: dict[str, int] = {}
    for row in rows:
        names = names_in(row["infotext"]) | names_in(row["prompt"])
        if len(names) != 1:
            continue
        (name,) = names
        picked.setdefault(name, int(row["id"]))
    return picked
