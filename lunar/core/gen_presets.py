"""Saved generation presets, server side.

A preset is one snapshot of a generation tab's form: prompts, checkpoint,
sampler, size, seed group, hires, the upscale block, the script axes, and on
img2img the denoising knobs. Never the picture itself.

The tabs keep separate sets, because a txt2img preset applied to a repaint
would be a different job, and img2img and Inpaint are separate tabs with
separate forms. Each set is a plain ``name -> snapshot`` mapping in
``ui.gen_presets``, and ``ui.gen_preset_default`` names the one each tab starts
from.

Nothing here knows what a snapshot *means*: the browser owns that shape and
merges what it reads onto its own defaults. This module only makes sure that
what lands in ``user.yaml`` is a named, bounded, JSON-serialisable object, so a
browser bug cannot write rubbish into a config file the whole app reads.
"""

from __future__ import annotations

import json
from typing import Any

#: the tabs that own a preset set
TABS: tuple[str, ...] = ("txt2img", "img2img", "inpaint")

#: the longest a user may name a preset, and how many they may keep per tab
MAX_NAME = 40
MAX_PRESETS = 50

#: the largest one snapshot may be, as JSON. A form is a few kilobytes; this
#: is roomy enough for any of them and small enough that fifty of them cannot
#: turn user.yaml into something the server is slow to read.
MAX_SNAPSHOT_BYTES = 64 * 1024


def clean_tab(tab: Any) -> str:
    """Validate a tab name. Raises :class:`ValueError` on anything else."""
    if not isinstance(tab, str) or tab.strip() not in TABS:
        raise ValueError(f"tab must be one of {', '.join(TABS)}")
    return tab.strip()


def clean_name(name: Any) -> str:
    """Validate a preset name. Raises :class:`ValueError` on anything bad."""
    if not isinstance(name, str):
        raise ValueError("a preset name must be text")
    clean = name.strip()
    if not 1 <= len(clean) <= MAX_NAME:
        raise ValueError(f"a preset name must be 1 to {MAX_NAME} characters")
    return clean


def clean_snapshot(payload: Any) -> dict[str, Any]:
    """Validate one snapshot. Raises :class:`ValueError` on anything bad.

    The contents are not inspected -- the browser owns the shape, and a build
    that adds a field must not need a server change to save it. What is
    checked is that this is a JSON object and that it is not enormous.
    """
    if not isinstance(payload, dict):
        raise ValueError("a preset must be an object")
    if any(not isinstance(key, str) for key in payload):
        raise ValueError("every key of a preset must be text")
    try:
        encoded = json.dumps(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError("a preset must be plain JSON data") from exc
    if len(encoded.encode("utf-8")) > MAX_SNAPSHOT_BYTES:
        raise ValueError(
            f"a preset must be under {MAX_SNAPSHOT_BYTES // 1024} KB"
        )
    return json.loads(encoded)


def user_presets(stored: Any) -> dict[str, dict[str, dict[str, Any]]]:
    """The saved presets, per tab, with anything unreadable dropped.

    Lenient on the way out, because a hand-edited ``user.yaml`` must not stop
    the page from rendering; strict on the way in, via :func:`clean_snapshot`.
    """
    out: dict[str, dict[str, dict[str, Any]]] = {tab: {} for tab in TABS}
    if not isinstance(stored, dict):
        return out
    for tab in TABS:
        bucket = stored.get(tab)
        if not isinstance(bucket, dict):
            continue
        for name, value in bucket.items():
            if not isinstance(name, str):
                continue
            clean = name.strip()
            if not clean or not isinstance(value, dict):
                continue
            if any(not isinstance(key, str) for key in value):
                continue
            out[tab][clean] = dict(value)
    return out


def defaults(stored: Any, presets: dict[str, dict[str, Any]] | None = None) -> dict[str, str | None]:
    """Which preset each tab starts from, or ``None``.

    A name that is not a preset of that tab reads as ``None``: a set deleted
    by hand out of ``user.yaml`` must not leave a tab pointing at nothing.
    """
    out: dict[str, str | None] = {tab: None for tab in TABS}
    if not isinstance(stored, dict):
        return out
    for tab in TABS:
        value = stored.get(tab)
        if not isinstance(value, str):
            continue
        clean = value.strip()
        if not clean:
            continue
        if presets is not None and clean not in presets.get(tab, {}):
            continue
        out[tab] = clean
    return out
