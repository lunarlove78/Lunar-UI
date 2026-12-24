"""LunarTrain option schema.

Public surface:
    MODES              ordered dict of the six training modes
    schema_for(mode)   JSON-serialisable description of one mode
    options_for(mode)  the Option objects that apply to one mode
    option_map(mode)   {key: Option} for the options of one mode
    defaults_for(mode) {key: default} including mode-specific overrides

Adding a model family: write ``app/schema/<family>.py`` exposing ``options()``
and ``MODES``, then add it to ``_FAMILIES`` below. Nothing else changes.
"""

from __future__ import annotations

from typing import Any

from . import anima, sdxl
from .common import (
    ALL_MODES,
    GROUPS,
    LEGACY_SUBSET_KEYS,
    SECRET_KEYS,
    Option,
    common_options,
)

_FAMILIES = (sdxl, anima)

MODES: dict[str, dict[str, Any]] = {}
for _fam in _FAMILIES:
    MODES.update(_fam.MODES)

# Fail fast if a family declares a mode that the mode-set constants don't know.
assert set(MODES) == set(ALL_MODES), (
    f"MODES {sorted(MODES)} does not match ALL_MODES {sorted(ALL_MODES)}"
)

_ALL_OPTIONS: list[Option] = [
    *common_options(),
    *sdxl.options(),
    *anima.options(),
]


def all_options() -> list[Option]:
    return list(_ALL_OPTIONS)


def options_for(mode: str) -> list[Option]:
    """Every Option that applies to ``mode``."""
    if mode not in MODES:
        raise KeyError(f"unknown mode: {mode}")
    return [o for o in _ALL_OPTIONS if mode in o.modes]


def option_map(mode: str) -> dict[str, Option]:
    """Options of ``mode`` keyed by ``key``."""
    return {o.key: o for o in options_for(mode)}


def defaults_for(mode: str) -> dict[str, Any]:
    """Default values for ``mode``, with the mode's own overrides applied."""
    out: dict[str, Any] = {}
    for o in options_for(mode):
        out[o.key] = o.default
    out.update(MODES[mode].get("defaults", {}))
    return out


def schema_for(mode: str) -> dict[str, Any]:
    """JSON-serialisable schema for one mode, for the web UI."""
    info = MODES[mode] if mode in MODES else None
    if info is None:
        raise KeyError(f"unknown mode: {mode}")
    opts = options_for(mode)
    return {
        "mode": info["id"],
        "label": info["label"],
        "family": info["family"],
        "kind": info["kind"],
        "script": info["script"],
        "network_module": info["network_module"],
        "groups": list(GROUPS),
        "secret_keys": sorted(SECRET_KEYS),
        "options": [o.as_dict() for o in opts],
        "defaults": defaults_for(mode),
    }


def modes_summary() -> list[dict[str, Any]]:
    return [
        {
            "id": m["id"],
            "label": m["label"],
            "family": m["family"],
            "kind": m["kind"],
            "script": m["script"],
        }
        for m in MODES.values()
    ]


__all__ = [
    "MODES",
    "GROUPS",
    "LEGACY_SUBSET_KEYS",
    "SECRET_KEYS",
    "Option",
    "all_options",
    "defaults_for",
    "modes_summary",
    "option_map",
    "options_for",
    "schema_for",
]
