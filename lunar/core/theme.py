"""The palette, server side.

A theme used to be one of three names. It is now the whole colour set: the
eighteen tokens in :data:`THEME_KEYS`, each a ``#rrggbb``, kept in
``ui.theme_colors``, plus any number of named sets in ``ui.theme_presets``, plus
the optional overrides in :data:`OPTIONAL_THEME_KEYS` that a set may leave out.

Nothing here renders anything. It exists so the browser cannot write rubbish
into ``user.yaml``: every value that lands on disk has been through
:func:`clean_colors`, and every preset name through :func:`clean_name`.
"""

from __future__ import annotations

import re
from typing import Any

#: every editable token, in the order the editor lists them
THEME_KEYS: tuple[str, ...] = (
    "ink",
    "panel",
    "panel-hi",
    "panel-lift",
    "bone",
    "dim",
    "quiet",
    "faint",
    "work",
    "calm",
    "alert",
    "line",
    "btn-bg",
    "btn-fg",
    "btn-hover",
    "scrim-color",
    "select",
    "brush",
)

#: tokens a theme MAY carry and usually does not.
#:
#: The eighteen above are the palette: each one paints something, so each one
#: has to have a value. These two are overrides -- the Generate button reads
#: ``--bone`` and ``--ink`` until a theme says otherwise -- so "absent" is a
#: state they have to be able to be in. They are never filled from a default,
#: which is what keeps a preset saved before they existed valid.
OPTIONAL_THEME_KEYS: tuple[str, ...] = (
    "gen-bg",
    "gen-fg",
    # the square Stop & Unload button beside Generate; ``--alert`` until set
    "halt-bg",
)

_KEYS = frozenset(THEME_KEYS)
_OPTIONAL = frozenset(OPTIONAL_THEME_KEYS)

#: the longest a user may name a preset, and how many they may keep
MAX_NAME = 40
MAX_PRESETS = 50

_HEX = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

#: Warm, the original world; the values ``styles.css`` carries on :root
WARM: dict[str, str] = {
    "ink": "#100e0b",
    "panel": "#17150f",
    "panel-hi": "#1f1c15",
    "panel-lift": "#26221a",
    "bone": "#e9e3d4",
    "dim": "#b3ac9c",
    "quiet": "#9a9384",
    "faint": "#4c473d",
    "work": "#c2a25d",
    "calm": "#9dab8c",
    "alert": "#bb6a4c",
    "line": "#e9e3d4",
    "btn-bg": "#fffaf0",
    "btn-fg": "#180d07",
    "btn-hover": "#c8785a",
    "scrim-color": "#0a0907",
    "select": "#c2a25d",
    "brush": "#e9e3d4",
}

#: Lunar, the palette the UI ships on: warm's accents over violet-slate
#: surfaces, with the three text tiers lifted so they clear the lighter panels
LUNAR: dict[str, str] = {
    **WARM,
    "ink": "#151423",
    "panel": "#2d2945",
    "panel-hi": "#353254",
    "panel-lift": "#473d74",
    "bone": "#e0e0e0",
    "dim": "#d2cec4",
    "quiet": "#aea99d",
    "scrim-color": "#12101d",
}

#: the two old tints: warm, with its four surfaces and its scrim re-coloured
BLUE: dict[str, str] = {
    **WARM,
    "ink": "#10141f",
    "panel": "#1a1e27",
    "panel-hi": "#202938",
    "panel-lift": "#263449",
    "scrim-color": "#10141f",
}

VIOLET: dict[str, str] = {
    **WARM,
    "ink": "#12101d",
    "panel": "#1c1a27",
    "panel-hi": "#242037",
    "panel-lift": "#2c2647",
    "scrim-color": "#12101d",
}

#: the presets that ship with Lunar; never overwritten, never deleted
BUILTINS: dict[str, dict[str, str]] = {
    "Lunar": LUNAR,
    "Warm": WARM,
    "Blue": BLUE,
    "Violet": VIOLET,
}

DEFAULT_PRESET = "Lunar"

#: which built-in each legacy ``ui.theme`` value now stands for. "dark" was the
#: name the one original theme carried before it was called warm.
_LEGACY = {
    "lunar": "Lunar",
    "warm": "Warm",
    "blue": "Blue",
    "violet": "Violet",
    "dark": "Warm",
}


def normalise_hex(value: Any) -> str | None:
    """``#rrggbb`` in lower case, or ``None`` if this is not a colour.

    ``#abc`` expands to ``#aabbcc``; case and surrounding space do not matter.
    Nothing else is accepted: a named colour or an ``rgb()`` would reach the
    browser as a token it cannot put in a swatch.
    """
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if not _HEX.match(text):
        return None
    if len(text) == 4:
        return "#" + "".join(channel * 2 for channel in text[1:])
    return text


def preset_for_legacy_theme(value: Any) -> str:
    """The built-in a stored ``ui.theme`` means, Lunar for anything unknown."""
    if not isinstance(value, str):
        return DEFAULT_PRESET
    return _LEGACY.get(value.strip().lower(), DEFAULT_PRESET)


def clean_colors(payload: Any) -> dict[str, str]:
    """Validate a whole colour set. Raises :class:`ValueError` on anything bad.

    Every key must be one of :data:`THEME_KEYS` or :data:`OPTIONAL_THEME_KEYS`
    and every value a hex colour. A palette key that is simply absent is filled
    from Lunar, so a partial set is legal and a *wrong* set is not; an optional
    key that is absent stays absent, because there is nothing to fill it with.
    """
    if not isinstance(payload, dict):
        raise ValueError("colors must be an object")
    unknown = sorted(key for key in payload if key not in _KEYS and key not in _OPTIONAL)
    if unknown:
        raise ValueError(f"unknown colour key: {', '.join(unknown)}")
    out = dict(LUNAR)
    for key, value in payload.items():
        hex_value = normalise_hex(value)
        if hex_value is None:
            raise ValueError(f"{key} is not a #rrggbb colour")
        out[key] = hex_value
    return out


def clean_name(name: Any) -> str:
    """Validate a preset name. Raises :class:`ValueError` on anything bad."""
    if not isinstance(name, str):
        raise ValueError("a preset name must be text")
    clean = name.strip()
    if not 1 <= len(clean) <= MAX_NAME:
        raise ValueError(f"a preset name must be 1 to {MAX_NAME} characters")
    if clean in BUILTINS:
        raise ValueError(f"{clean} is a built-in preset and cannot be replaced")
    return clean


def user_presets(stored: Any) -> dict[str, dict[str, str]]:
    """The saved presets, with anything unreadable or built-in dropped.

    Lenient on the way out, because a hand-edited ``user.yaml`` must not stop
    the Settings page from rendering; strict on the way in, via
    :func:`clean_colors`.
    """
    out: dict[str, dict[str, str]] = {}
    if not isinstance(stored, dict):
        return out
    for name, value in stored.items():
        if not isinstance(name, str):
            continue
        clean = name.strip()
        if not clean or clean in BUILTINS:
            continue
        if not isinstance(value, dict):
            continue
        out[clean] = _merge(value)
    return out


def _merge(saved: dict[Any, Any]) -> dict[str, str]:
    """Lunar, with whatever of ``saved`` is readable over it.

    Lenient: this is the way *out*, where a hand-edited ``user.yaml`` must not
    stop the Settings page from rendering. An optional key is carried through
    when it is there and left out when it is not.
    """
    merged = dict(LUNAR)
    for key, raw in saved.items():
        hex_value = normalise_hex(raw)
        if hex_value is None:
            continue
        if key in _KEYS or key in _OPTIONAL:
            merged[key] = hex_value
    return merged


def colors_from_settings(saved: Any, legacy_theme: Any) -> dict[str, str]:
    """What the colours are, given what is on disk.

    ``ui.theme_colors`` wins. With nothing saved there, the old ``ui.theme``
    name picks its built-in, so an install that has been running since before
    the editor existed keeps the tint it was using.
    """
    if isinstance(saved, dict) and saved:
        return _merge(saved)
    return dict(BUILTINS[preset_for_legacy_theme(legacy_theme)])
