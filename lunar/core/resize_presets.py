"""Saved dataset-resize presets, server side.

A preset is one snapshot of the Resize form: the size window, the bucket step,
the upscaler and the file format. Never the dataset folder, for the
reason a Tagger preset never carries one: it is about the images in front of
you, not about the way of resizing them.

The set lives in ``ui.resize_presets`` and ``ui.resize_preset_default`` names
the one the form starts from. Name rules and the count cap are the generation
presets', so all three kinds behave the same.
"""

from __future__ import annotations

from typing import Any

from .gen_presets import MAX_NAME, MAX_PRESETS, clean_name

__all__ = ["MAX_NAME", "MAX_PRESETS", "clean_name", "clean_snapshot", "user_presets",
           "default_name"]


def clean_snapshot(payload: Any) -> dict[str, Any]:
    """One preset, validated as a job would be. Raises :class:`ValueError`."""
    from ..tagger.resize import ResizeSettings

    if not isinstance(payload, dict):
        raise ValueError("a preset must be an object")
    known = {key: payload[key] for key in ResizeSettings.model_fields if key in payload}
    try:
        return ResizeSettings(**known).model_dump()
    except Exception as exc:  # pydantic's own message is the useful one
        raise ValueError(f"that preset cannot be run: {exc}") from exc


def user_presets(stored: Any) -> dict[str, dict[str, Any]]:
    """The saved presets, with anything unreadable dropped.

    Lenient on the way out, because a hand-edited ``user.yaml`` must not stop
    the page from rendering; strict on the way in, via :func:`clean_snapshot`.
    """
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(stored, dict):
        return out
    for name, value in stored.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(value, dict):
            continue
        out[name.strip()] = dict(value)
    return out


def default_name(stored: Any, presets: dict[str, Any] | None = None) -> str | None:
    """Which preset the form starts from, or ``None`` for one that is gone."""
    if not isinstance(stored, str):
        return None
    clean = stored.strip()
    if not clean:
        return None
    if presets is not None and clean not in presets:
        return None
    return clean
