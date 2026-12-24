"""End-to-end check: for each of the six modes, the command the builder
produces from that mode's base preset is accepted by the real argument parser
of the real training script.

This runs the script's own ``setup_parser`` / ``parse_args`` /
``read_config_from_file`` path (see ``_parse_check.py``) and stops before
training. No model weights are read.

Skipped when sd-scripts or the venv is absent.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.builder import build
from app.presets import load_preset
from app.schema import MODES

from conftest import ROOT, SD_SCRIPTS, VENV_PYTHON, needs_sd_scripts, values_for

pytestmark = needs_sd_scripts

CHECKER = Path(__file__).resolve().parent / "_parse_check.py"


def _run_parse_check(script: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(VENV_PYTHON), str(CHECKER), script, *args],
        cwd=str(SD_SCRIPTS),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        env={**_env()},
    )


def _env() -> dict[str, str]:
    import os

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["HF_HOME"] = str(ROOT / "cache" / "hf")
    env["TORCH_HOME"] = str(ROOT / "cache" / "torch")
    return env


PRESET_CASES = [(mode, f"{mode}-24gb") for mode in MODES] + [
    (mode, f"{mode}-quality-{goal}")
    for mode, info in MODES.items()
    for goal in (["character", "style"] if info["kind"] == "lora" else ["style", "broad-dataset"])
]


@pytest.mark.parametrize("mode,preset_id", PRESET_CASES, ids=[p for _, p in PRESET_CASES])
def test_base_preset_command_parses(mode, preset_id, tmp_path, fake_model_paths):
    if not VENV_PYTHON.is_file():
        pytest.skip("venv missing (run install.bat)")

    preset = load_preset(preset_id, builtin=True)
    values = values_for(mode, preset["values"], fake_model_paths)
    values['sample_prompts'] = 'a portrait of test_subject --s 42'
    res = build(mode, values, tmp_path / "run")
    assert res["errors"] == [], res["errors"]

    assert Path(res["command"][5]).name == "sd_launch.py"
    script = Path(res["command"][6]).name
    assert script == MODES[mode]["script"]
    # everything after the script path is what the script's parser sees
    args = res["command"][7:]

    proc = _run_parse_check(script, args)
    assert proc.returncode == 0, (
        f"{mode}: parse failed\n--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr[-4000:]}"
    )
    assert "PARSE_OK" in proc.stdout


def test_unknown_flag_is_actually_rejected(tmp_path, fake_model_paths):
    """Sanity check that the harness would catch a bad flag."""
    if not VENV_PYTHON.is_file():
        pytest.skip("venv missing (run install.bat)")
    preset = load_preset("sdxl_lora-24gb", builtin=True)
    values = values_for("sdxl_lora", preset["values"], fake_model_paths)
    values["extra_args"] = "--definitely_not_a_real_flag 1"
    res = build("sdxl_lora", values, tmp_path / "run")
    proc = _run_parse_check("sdxl_train_network.py", res["command"][7:])
    assert proc.returncode != 0
