"""Run one sd-scripts training script with LunarTrain's file naming.

accelerate launches this file instead of the sd-scripts script itself:

    accelerate launch app/sd_launch.py <sd-scripts script> <its arguments>

Before the script runs, the epoch file-name templates in
``library/checkpoint_io.py`` are switched from six digits to three, so
checkpoints save as ``name-001.safetensors`` and states as
``name-001-state``. Every save and every save_last_n_epochs cleanup in
sd-scripts formats through these module globals, so saving and removing old
files stay in step. sd-scripts itself is left untouched, so the installer's
``git pull --ff-only`` keeps working.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

EPOCH_DIGITS = 3


def patch_names() -> None:
    from library import checkpoint_io as ci

    ci.EPOCH_FILE_NAME = "{}-{:0%dd}" % EPOCH_DIGITS
    ci.EPOCH_STATE_NAME = "{}-{:0%dd}-state" % EPOCH_DIGITS
    ci.EPOCH_DIFFUSERS_DIR_NAME = "{}-{:0%dd}" % EPOCH_DIGITS


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: sd_launch.py <sd-scripts script> [args...]")
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    patch_names()
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
