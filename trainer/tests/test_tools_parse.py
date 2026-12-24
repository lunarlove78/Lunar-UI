"""Each tool command LunarTrain builds is accepted by the real script's parser.

Three of the four subprocess tools expose ``setup_parser``, so their real
parser runs in a subprocess (see ``_tool_parse_check.py``) and stops before
the tool does any work. ``convert_anima_lora_to_comfy.py`` builds its parser
inside ``__main__``, so that one is run for real against a tiny file and the
check is that it got past argparse.

Skipped when sd-scripts or the venv is absent.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from app import tools

from conftest import ROOT, SD_SCRIPTS, VENV_PYTHON, needs_sd_scripts

pytestmark = needs_sd_scripts

CHECKER = Path(__file__).resolve().parent / "_tool_parse_check.py"

# script path inside sd-scripts -> the module that owns setup_parser
PARSEABLE = {
    "lora_extract": "networks/extract_lora_from_models.py",
    "lora_merge": "networks/sdxl_merge_lora.py",
    "lora_resize": "networks/resize_lora.py",
}


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["HF_HOME"] = str(ROOT / "cache" / "hf")
    env["TORCH_HOME"] = str(ROOT / "cache" / "torch")
    return env


def _parse_check(script: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(VENV_PYTHON), str(CHECKER), script, *args],
        cwd=str(SD_SCRIPTS),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=900, env=_env(),
    )


@pytest.fixture
def lora_file(tmp_path):
    header = {
        "lora_unet_a.lora_down.weight": {
            "dtype": "F16", "shape": [8, 320], "data_offsets": [0, 0]},
        "__metadata__": {"ss_network_dim": "8", "ss_network_alpha": "4"},
    }
    blob = json.dumps(header).encode("utf-8")
    p = tmp_path / "a.safetensors"
    with p.open("wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
    return p


def _values(tool_id: str, tmp_path: Path, lora: Path) -> dict:
    out = str(tmp_path / "out.safetensors")
    return {
        "lora_extract": {
            "model_org": str(lora), "model_tuned": str(lora), "save_to": out,
            "dim": 32, "device": "cuda", "save_precision": "fp16",
            "clamp_quantile": 0.99, "min_diff": 0.01,
            "load_original_model_to": "cpu", "load_tuned_model_to": "cpu",
        },
        "lora_merge": {
            "save_to": out, "loras": [{"path": str(lora), "strength": 0.8}],
            "precision": "float", "save_precision": "fp16", "concat": True,
        },
        "lora_resize": {
            "model": str(lora), "save_to": out, "new_rank": 4,
            "save_precision": "fp16", "device": "cuda", "verbose": True,
            "dynamic_method": "sv_ratio", "dynamic_param": 2.0,
        },
    }[tool_id]


@pytest.mark.parametrize("tool_id", sorted(PARSEABLE))
def test_tool_command_parses(tool_id, tmp_path, lora_file):
    if not VENV_PYTHON.is_file():
        pytest.skip("venv missing (run install.bat)")

    res = tools.build_command(tool_id, _values(tool_id, tmp_path, lora_file))
    assert res["errors"] == [], res["errors"]

    script = PARSEABLE[tool_id]
    assert Path(res["command"][1]) == (SD_SCRIPTS / script).resolve() \
        or Path(res["command"][1]).name == Path(script).name
    args = res["command"][2:]

    proc = _parse_check(script, args)
    assert proc.returncode == 0, (
        f"{tool_id}: parse failed\n--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr[-4000:]}"
    )
    assert "PARSE_OK" in proc.stdout


def test_unknown_tool_flag_is_rejected(tmp_path, lora_file):
    """The harness would catch a flag the real parser does not know."""
    if not VENV_PYTHON.is_file():
        pytest.skip("venv missing (run install.bat)")
    proc = _parse_check(
        "networks/resize_lora.py",
        ["--model", str(lora_file), "--definitely_not_a_real_flag", "1"],
    )
    assert proc.returncode != 0


def test_anima_comfy_command_gets_past_argparse(tmp_path, lora_file):
    """No ``setup_parser`` on this one, so run it and check where it fails."""
    if not VENV_PYTHON.is_file():
        pytest.skip("venv missing (run install.bat)")
    out = tmp_path / "comfy.safetensors"
    res = tools.build_command("anima_comfy", {
        "src_path": str(lora_file), "dst_path": str(out), "reverse": False,
    })
    assert res["errors"] == []
    proc = subprocess.run(
        res["command"], cwd=str(SD_SCRIPTS),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=900, env=_env(),
    )
    blob = (proc.stdout or "") + (proc.stderr or "")
    assert "unrecognized arguments" not in blob, blob[-3000:]
    assert "the following arguments are required" not in blob, blob[-3000:]
    assert "invalid choice" not in blob, blob[-3000:]
