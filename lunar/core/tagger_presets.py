"""Saved Tagger presets, server side.

A preset is one snapshot of the Tagger form: the mode, the thresholds, the
caption controls, the tag rules, and the four rule boxes as the text they are
typed in. Never the two folder paths -- those are about the set of images in
front of you, not about the way of tagging, and a preset that moved your output
folder out from under you would be a trap.

There is one set, in ``ui.tagger_presets``, because there is one Tagger tab, and
``ui.tagger_preset_default`` names the one it starts from. The name rules and
the count cap are the generation presets', so the two behave the same.

Unlike a generation preset, the config half is validated against
:class:`~lunar.tagger.schemas.TaggerConfig` on the way in: the Tagger's shape is
a pydantic model already, so a preset that cannot be run is a preset worth
refusing at the door rather than one that 422s on Start.
"""

from __future__ import annotations

from typing import Any

from .gen_presets import MAX_NAME, MAX_PRESETS, clean_name

__all__ = ["MAX_NAME", "MAX_PRESETS", "MAX_DRAFT_CHARS", "DRAFTS", "clean_name",
           "clean_snapshot", "user_presets", "default_name"]

#: the four text boxes behind the list-shaped operators
DRAFTS: tuple[str, ...] = ("replace", "remove", "prepend", "append")

#: the longest one draft box may be. A long remove list is a few hundred
#: characters; this is roomy and still far too small to bloat user.yaml.
MAX_DRAFT_CHARS = 8_000

#: the path a preset never carries
SKIPPED_KEYS: tuple[str, ...] = ("input_dir",)


def _clean_drafts(payload: Any) -> dict[str, str]:
    """The four boxes as four strings. Raises :class:`ValueError` on anything bad."""
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError("the rule boxes must be an object")
    out: dict[str, str] = {}
    for key in DRAFTS:
        value = payload.get(key, "")
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ValueError(f"the {key} box must be text")
        if len(value) > MAX_DRAFT_CHARS:
            raise ValueError(f"the {key} box must be under {MAX_DRAFT_CHARS} characters")
        out[key] = value
    return out


def clean_config(payload: Any) -> dict[str, Any]:
    """One config, validated as a job would be, with the path dropped."""
    from ..tagger.schemas import TaggerConfig

    if not isinstance(payload, dict):
        raise ValueError("a preset must carry a config object")
    try:
        config = TaggerConfig(**{**payload, "input_dir": ""})
    except Exception as exc:  # pydantic's own message is the useful one
        raise ValueError(f"that config cannot be run: {exc}") from exc
    dumped = config.model_dump()
    for key in SKIPPED_KEYS:
        dumped.pop(key, None)
    return dumped


def clean_snapshot(payload: Any) -> dict[str, Any]:
    """Validate one snapshot. Raises :class:`ValueError` on anything bad."""
    if not isinstance(payload, dict):
        raise ValueError("a preset must be an object")
    return {
        "config": clean_config(payload.get("config")),
        "drafts": _clean_drafts(payload.get("drafts")),
    }


def user_presets(stored: Any) -> dict[str, dict[str, Any]]:
    """The saved presets, with anything unreadable dropped.

    Lenient on the way out, because a hand-edited ``user.yaml`` must not stop
    the page from rendering; strict on the way in, via :func:`clean_snapshot`.
    """
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(stored, dict):
        return out
    for name, value in stored.items():
        if not isinstance(name, str):
            continue
        clean = name.strip()
        if not clean or not isinstance(value, dict):
            continue
        config = value.get("config")
        if not isinstance(config, dict):
            continue
        drafts = value.get("drafts")
        out[clean] = {
            "config": dict(config),
            "drafts": {
                key: text
                for key, text in (drafts or {}).items()
                if key in DRAFTS and isinstance(text, str)
            }
            if isinstance(drafts, dict)
            else {},
        }
    return out


def default_name(stored: Any, presets: dict[str, Any] | None = None) -> str | None:
    """Which preset the tab starts from, or ``None``.

    A name that is not a preset reads as ``None``: one deleted by hand out of
    ``user.yaml`` must not leave the tab pointing at nothing.
    """
    if not isinstance(stored, str):
        return None
    clean = stored.strip()
    if not clean:
        return None
    if presets is not None and clean not in presets:
        return None
    return clean
