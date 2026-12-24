"""Every base preset's dataset.toml must pass sd-scripts' own validator.

The argparse checks do not cover the dataset config: it is validated by a
separate voluptuous schema at train start, which is strict about types.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

from app import builder
from app.schema import option_map

from conftest import values_for

ROOT = Path(__file__).resolve().parent.parent
SD_SCRIPTS = ROOT / "sd-scripts"
PRESETS = sorted((ROOT / "presets" / "base").glob("*.toml"))


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.stem)
def test_dataset_config_passes_sd_scripts_validator(preset, fake_model_paths, tmp_path):
    if not SD_SCRIPTS.is_dir():
        pytest.skip("sd-scripts is not installed")
    sys.path.insert(0, str(SD_SCRIPTS))
    try:
        from library.config_util import ConfigSanitizer
    finally:
        sys.path.remove(str(SD_SCRIPTS))

    data = tomllib.loads(preset.read_text(encoding="utf-8"))
    mode = data["mode"]
    values = values_for(mode, data["values"], fake_model_paths)
    # the browser posts whole floats as ints (0.0 arrives as 0), and options
    # the preset leaves out arrive with their schema default
    for key, o in option_map(mode).items():
        if o.type == "float":
            v = values.get(key, o.default)
            if isinstance(v, float) and v.is_integer():
                values[key] = int(v)
    res = builder.build(mode, values, tmp_path / "run")
    assert not res["errors"], res["errors"]

    written = tomllib.loads(
        Path(res["files"]["dataset.toml"]).read_text(encoding="utf-8"))
    assert isinstance(written["general"]["resolution"], list)
    # same flags train_network.py and the fine-tune scripts pass
    ConfigSanitizer(True, True, False, True).sanitize_user_config(written)
