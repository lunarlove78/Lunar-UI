import subprocess
import sys

from app.paths import ROOT

SD = ROOT / "sd-scripts"


def test_launcher_names_epochs_with_three_digits(tmp_path):
    """Runs a stand-in script through the launcher against the real sd-scripts
    library: epoch files and states come out as name-007."""
    probe = SD / "_lunartrain_probe.py"
    probe.write_text(
        "import argparse, sys\n"
        "from library import checkpoint_io as ci\n"
        "a = argparse.Namespace(output_name='lora')\n"
        "print(ci.get_epoch_ckpt_name(a, '.safetensors', 7))\n"
        "print(ci.EPOCH_STATE_NAME.format('lora', 7))\n"
        "print(sys.argv[1:])\n",
        encoding="utf-8",
    )
    try:
        out = subprocess.run(
            [sys.executable, str(ROOT / "app" / "sd_launch.py"), str(probe), "--x", "1"],
            cwd=str(SD), capture_output=True, text=True, timeout=300,
        )
    finally:
        probe.unlink()
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    assert lines[-3:] == ["lora-007.safetensors", "lora-007-state", "['--x', '1']"]
