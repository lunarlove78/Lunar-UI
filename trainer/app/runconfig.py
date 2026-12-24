"""Run configs: one TOML file holding everything a run needs.

A preset is a starting point you pick from a list; a run config is a file
that sits next to your dataset and says exactly what this model was trained
with, train folder included. The two are deliberately separate, and they
share one thing: the same :func:`app.presets.validate_values` pass, so a
secret can no more reach a run config than it can reach a preset.

    kind = "lunartrain-run"
    version = 1
    mode = "sdxl_vpred_lora"
    name = "mylora"

    [values]
    train_dir = "D:/training/mylora"
    ...

Every successful Start writes ``<train_dir>/<output_name>.run.toml``, so the
file is there whether or not anyone asked for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tomli_w

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from .presets import validate_values
from .schema import MODES

KIND = "lunartrain-run"
VERSION = 1
SUFFIX = ".run.toml"


class RunConfigError(Exception):
    pass


def _check_path(path: Any) -> Path:
    raw = "" if path is None else str(path).strip()
    if not raw:
        raise RunConfigError("Give the run config a file path.")
    p = Path(raw).expanduser()
    if p.suffix.lower() != ".toml":
        raise RunConfigError("A run config has to be a .toml file.")
    return p


def default_name(train_dir: Any, output_name: Any) -> str:
    """The file a Start writes by itself: ``<output_name>.run.toml``."""
    stem = "" if output_name is None else str(output_name).strip()
    if stem and (stem in (".", "..") or any(c in stem for c in '/\\:*?"<>|')):
        raise RunConfigError("Model name must be a file name, without path separators.")
    return (stem or "run") + SUFFIX


def default_path(train_dir: Any, output_name: Any) -> Path | None:
    raw = "" if train_dir is None else str(train_dir).strip()
    if not raw:
        return None
    return Path(raw).expanduser() / default_name(train_dir, output_name)


def _is_run_config(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return False
    return isinstance(data, dict) and data.get("kind") == KIND


def export_run_config(
    path: Any,
    mode: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    """Write one run config. Refuses to overwrite a file that is not one."""
    p = _check_path(path)
    if not isinstance(mode, str) or mode not in MODES:
        raise RunConfigError(f"unknown mode: {mode}")
    if p.exists():
        if not p.is_file():
            raise RunConfigError(f"That path is not a file: {p}")
        if not _is_run_config(p):
            raise RunConfigError(
                f"{p.name} is not a LunarTrain run config, so it was left "
                "alone. Choose another file name."
            )

    clean, warnings = validate_values(mode, values or {})
    clean = {k: v for k, v in clean.items() if v is not None}
    payload = {
        "kind": KIND,
        "version": VERSION,
        "mode": mode,
        "name": str(clean.get("output_name") or p.name[: -len(SUFFIX)] or p.stem),
        "values": clean,
    }
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(tomli_w.dumps(payload), encoding="utf-8")
    except OSError as exc:
        raise RunConfigError(f"Could not write {p}: {exc}") from exc
    return {
        "path": str(p),
        "mode": mode,
        "name": payload["name"],
        "values": clean,
        "warnings": warnings,
    }


def import_run_config(path: Any) -> dict[str, Any]:
    """Read one run config back into a mode and a values dict."""
    p = _check_path(path)
    if not p.is_file():
        raise RunConfigError(f"No such file: {p}")
    try:
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    except OSError as exc:
        raise RunConfigError(f"Could not read {p}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise RunConfigError(f"{p.name} is not valid TOML: {exc}") from exc

    if not isinstance(data, dict) or data.get("kind") != KIND:
        raise RunConfigError(
            f"{p.name} is not a LunarTrain run config. A run config starts "
            f'with kind = "{KIND}".'
        )
    mode = data.get("mode")
    if not isinstance(mode, str) or mode not in MODES:
        raise RunConfigError(f"{p.name}: unknown or missing mode {mode!r}")

    if data.get("version") != VERSION:
        raise RunConfigError(f"{p.name}: unsupported run config version.")
    if not isinstance(data.get("values"), dict):
        raise RunConfigError(f"{p.name}: values must be a TOML table.")

    clean, warnings = validate_values(mode, data.get("values") or {})
    return {
        "path": str(p),
        "mode": mode,
        "name": data.get("name") or p.stem,
        "values": clean,
        "warnings": warnings,
    }


def write_for_run(
    mode: str,
    values: dict[str, Any],
) -> dict[str, Any] | None:
    """The automatic write on Start. Returns None when there is nowhere to go."""
    p = default_path(values.get("train_dir"), values.get("output_name"))
    if p is None:
        return None
    return export_run_config(p, mode, values)
