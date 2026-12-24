"""Verify the schema against reality: every (flag, mode) pair LunarTrain can
emit as a CLI argument must be accepted by that mode's sd-scripts script.

Skipped when sd-scripts or the venv is absent.
"""

from __future__ import annotations

import os
import re
import subprocess

import pytest

from app.schema import MODES, options_for

from conftest import SD_SCRIPTS, VENV_PYTHON, needs_sd_scripts

pytestmark = needs_sd_scripts


@pytest.fixture(scope="module")
def accepted_flags():
    if not VENV_PYTHON.is_file():
        pytest.skip("venv missing (run install.bat)")
    # The help text carries Japanese, so the child needs UTF-8 whatever the
    # console code page is. Without this the whole check silently skips.
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    out: dict[str, set[str]] = {}
    for info in MODES.values():
        script = info["script"]
        if script in out:
            continue
        proc = subprocess.run(
            [str(VENV_PYTHON), str(SD_SCRIPTS / script), "--help"],
            cwd=str(SD_SCRIPTS),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            env=env,
        )
        if proc.returncode != 0:
            pytest.skip(f"{script} --help failed: {proc.stderr[-500:]}")
        flags = set(re.findall(r"--([A-Za-z0-9_]+)", proc.stdout))
        if not flags:
            pytest.skip(f"{script} --help produced no flags")
        out[script] = flags
    return out


@pytest.mark.parametrize("mode", list(MODES))
def test_every_cli_flag_is_accepted(mode, accepted_flags):
    script = MODES[mode]["script"]
    allowed = accepted_flags[script]
    missing = sorted(
        o.flag
        for o in options_for(mode)
        if o.emit == "cli" and o.flag and o.flag not in allowed
    )
    assert not missing, f"{mode} ({script}) does not accept: {missing}"


@pytest.mark.parametrize("mode", list(MODES))
def test_infrastructure_flags_are_accepted(mode, accepted_flags):
    """Flags the builder adds itself, outside the option registry."""
    script = MODES[mode]["script"]
    allowed = accepted_flags[script]
    needed = {"config_file", "dataset_config", "output_dir", "logging_dir"}
    if MODES[mode]["kind"] == "lora":
        needed |= {"network_module", "network_args"}
    if MODES[mode]["family"] == "sdxl":
        needed |= {"sdpa", "xformers", "mem_eff_attn"}
    assert needed <= allowed, f"{mode}: missing {sorted(needed - allowed)}"


def test_no_mode_declares_an_unknown_emit_target():
    for mode in MODES:
        for o in options_for(mode):
            assert o.emit in ("cli", "network_args", "optimizer_args", "dataset", "ui")
            if o.emit == "ui":
                assert o.flag is None, f"{o.key}: ui-only options must not carry a flag"
