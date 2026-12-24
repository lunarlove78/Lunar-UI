"""Presets: TOML files holding ``{mode, name, values}``.

``presets/base/`` ships with LunarTrain and is read-only.
``presets/user/`` is writable: save, load, delete.

On load, values are checked against the schema for their mode. Unknown keys
are dropped with a warning so presets written against an older schema keep
working, and a preset written when the dataset was a list of subsets is
migrated to the single dataset folder (see :func:`migrate_subsets`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import tomli_w

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from .schema import LEGACY_SUBSET_KEYS, MODES, option_map
from .schema.common import SECRET_KEYS

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "presets" / "base"
USER_DIR = ROOT / "presets" / "user"

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,80}$")


class PresetError(Exception):
    pass


def _check_name(name: str) -> str:
    name = (name or "").strip()
    if not _SAFE_NAME.match(name):
        raise PresetError(
            "Preset names may contain letters, digits, spaces, dots, dashes "
            "and underscores only."
        )
    return name


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")


def _path_for(name: str) -> Path:
    USER_DIR.mkdir(parents=True, exist_ok=True)
    p = (USER_DIR / f"{_slug(name)}.toml").resolve()
    if p.parent != USER_DIR.resolve():
        raise PresetError("Refusing to write outside presets/user.")
    return p


# ---------------------------------------------------------------- validation


def _common_parent(dirs: list[str]) -> str | None:
    """The folder all of ``dirs`` sit directly inside, if there is one."""
    parents = {str(Path(d).parent) for d in dirs}
    if len(parents) != 1:
        return None
    parent = parents.pop()
    return parent if Path(parent) != Path(dirs[0]) else None


_COUNTED = re.compile(r"^(\d+)_(.+)$")


def migrate_train_dir(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Turn an old ``dataset_dir`` into the ``train_dir`` it belongs to.

    The dataset folder used to be the folder of images. The train folder is
    the folder those counted folders sit in, so an old ``3_mychar`` value
    becomes its parent. An old value that is not a counted folder is not a
    train folder under any reading, so it is dropped and the user is told to
    set one rather than silently trained from the wrong place.
    """
    values = dict(values or {})
    old = values.pop("dataset_dir", None)
    notes: list[str] = []
    raw = "" if old is None else str(old).strip()
    if not raw:
        return values, notes
    if str(values.get("train_dir") or "").strip():
        return values, notes

    name = Path(raw).name
    m = _COUNTED.match(name)
    if m and int(m.group(1)) > 0:
        parent = str(Path(raw).parent)
        values["train_dir"] = parent
        notes.append(
            f"The old dataset folder was {raw}, one counted folder, so the "
            f"train folder is now {parent}."
        )
    else:
        values["train_dir"] = raw
        notes.append(
            f"The old dataset folder {raw} is now the train folder. "
            "Its dataset subfolders must be named like 1_mychar; loose images are ignored."
        )
    return values, notes


def migrate_subsets(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Turn an old ``values["subsets"]`` list into the one-folder shape.

    Presets and run snapshots written before the dataset became a single
    folder carried a list of subsets. Several subsets sitting inside one
    folder are exactly what a train folder is, so that parent becomes the
    train folder. Anything else lands in ``dataset_dir`` and
    :func:`migrate_train_dir` has the last word on it. The per-subset
    options that are now form-wide are taken from the first subset.
    """
    values = dict(values or {})
    subsets = values.pop("subsets", None)
    notes: list[str] = []
    if not isinstance(subsets, list) or not subsets:
        return values, notes

    rows = [dict(s or {}) for s in subsets]
    dirs = [str(r.get("image_dir") or "").strip() for r in rows]
    dirs = [d for d in dirs if d]

    folder = ""
    into = "dataset_dir"
    if len(dirs) == 1:
        folder = dirs[0]
    elif len(dirs) > 1:
        parent = _common_parent(dirs)
        if parent:
            folder = parent
            into = "train_dir"
            notes.append(
                f"This preset had {len(dirs)} subsets. They all sit inside "
                f"{parent}, so that is now the train folder."
            )
        else:
            folder = dirs[0]
            notes.append(
                f"This preset had {len(dirs)} subsets in unrelated folders. "
                f"Only {dirs[0]} was kept; check the train folder before training."
            )

    if folder and not str(values.get(into) or "").strip():
        values[into] = folder

    first = rows[0]
    for key in LEGACY_SUBSET_KEYS:
        if key == "num_repeats" and len(dirs) > 1:
            continue
        if key in first and values.get(key) is None:
            values[key] = first[key]
    return values, notes


def migrate_values(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Every shape migration, in order, for a preset or a run snapshot."""
    values, notes = migrate_subsets(values or {})
    values, more = migrate_train_dir(values)
    return values, notes + more


def validate_values(mode: str, values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Keep only keys the schema knows about for ``mode``.

    Returns ``(clean_values, warnings)``.
    """
    if mode not in MODES:
        raise PresetError(f"unknown mode: {mode}")
    omap = option_map(mode)
    warnings: list[str] = []
    clean: dict[str, Any] = {}

    values, notes = migrate_values(values or {})
    warnings.extend(notes)

    for key, val in values.items():
        if key in SECRET_KEYS:
            warnings.append(f"Dropped secret '{key}' from preset.")
            continue
        if key not in omap:
            warnings.append(f"Ignored unknown option '{key}' for mode {mode}.")
            continue
        clean[key] = val

    return clean, warnings


# ---------------------------------------------------------------- read


def _read(path: Path, builtin: bool) -> dict[str, Any]:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    mode = data.get("mode")
    if mode not in MODES:
        raise PresetError(f"{path.name}: unknown or missing mode {mode!r}")
    values, warnings = validate_values(mode, data.get("values") or {})
    return {
        "name": data.get("name") or path.stem,
        "mode": mode,
        "builtin": builtin,
        "file": path.name,
        "values": values,
        "warnings": warnings,
        "preserve_paths": builtin and data.get("preserve_paths") is True,
    }


def list_presets(mode: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for directory, builtin in ((BASE_DIR, True), (USER_DIR, False)):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.toml")):
            try:
                p = _read(path, builtin)
            except (PresetError, tomllib.TOMLDecodeError, OSError) as exc:
                out.append(
                    {
                        "name": path.stem,
                        "mode": None,
                        "builtin": builtin,
                        "file": path.name,
                        "values": {},
                        "warnings": [f"could not load: {exc}"],
                    }
                )
                continue
            if mode is None or p["mode"] == mode:
                out.append(p)
    return out


def load_preset(name: str, builtin: bool | None = None) -> dict[str, Any]:
    slug = _slug(name)
    candidates: list[tuple[Path, bool]] = []
    if builtin is not True:
        candidates.append((USER_DIR / f"{slug}.toml", False))
    if builtin is not False:
        candidates.append((BASE_DIR / f"{slug}.toml", True))
    for path, is_builtin in candidates:
        if path.is_file():
            return _read(path, is_builtin)
    raise PresetError(f"preset not found: {name}")


# ---------------------------------------------------------------- write


def save_preset(name: str, mode: str, values: dict[str, Any]) -> dict[str, Any]:
    name = _check_name(name)
    if mode not in MODES:
        raise PresetError(f"unknown mode: {mode}")
    clean, warnings = validate_values(mode, values)
    # TOML has no null, so an unset option is simply absent. The UI sends a
    # complete values dict with nulls for everything it has not set, at the
    # top level and inside each subset.
    clean = {k: v for k, v in clean.items() if v is not None}
    path = _path_for(name)
    payload = {"mode": mode, "name": name, "values": clean}
    path.write_text(tomli_w.dumps(payload), encoding="utf-8")
    return {
        "name": name,
        "mode": mode,
        "builtin": False,
        "file": path.name,
        "values": clean,
        "warnings": warnings,
    }


def delete_preset(name: str) -> dict[str, Any]:
    path = _path_for(name)
    if not path.is_file():
        raise PresetError(f"preset not found: {name}")
    path.unlink()
    return {"deleted": path.name}
