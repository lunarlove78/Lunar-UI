"""Where LunarTrain puts things.

One rule, in one place: a run's own folder lives inside the train folder, in
``_runs``. Nothing else in the app is allowed to spell that out, so the
builder, the runs store and the TensorBoard tool can never disagree.

    <train_dir>/
        1_mychar/                       a dataset folder
        mylora-001.safetensors          checkpoints, flat, like kohya_ss
        mylora.safetensors
        mylora.run.toml                 the run config
        sample/                         sd-scripts writes sample images here
        _runs/
            mylora-20261009-212634/     one run folder
                tensorboard/
                config.toml dataset.toml sample_prompts.txt
                train.log metrics.jsonl checkpoints.jsonl run.json

Runs made before the train folder existed sit in ``<project>/runs``. That
folder is never written to again, only read, so old saves stay listed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Runs made before the flat layout. Read-only from here on.
LEGACY_RUNS_DIR = ROOT / "runs"

# The folder inside a train folder that holds run folders. The leading
# underscore keeps it out of the dataset resolver, which only takes
# subfolders named "<number>_<name>".
RUNS_FOLDER = "_runs"

# sd-scripts writes sample images to "<output_dir>/sample" (see
# library/sampling.py: save_dir = args.output_dir + "/sample"). output_dir is
# the train folder, so that is where the samples are.
SAMPLE_FOLDER = "sample"


# Lunar points these at its own folders and its own allocator settings before
# this module is imported. A training process must not inherit any of them:
# PYTORCH_CUDA_ALLOC_CONF would change how it allocates, HF_HUB_CACHE would win
# over our HF_HOME, and Lunar empties its TMP folder.
_LUNAR_ENV = frozenset({
    "PYTORCH_CUDA_ALLOC_CONF",
    "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
    "TORCH_EXTENSIONS_DIR", "PYTORCH_KERNEL_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR",
    "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR",
    "UV_PROJECT_ENVIRONMENT", "UV_PYTHON_INSTALL_DIR", "UV_TOOL_DIR", "VIRTUAL_ENV",
})


def clean_env() -> dict[str, str]:
    """The environment for a training or tool process."""
    env = {k: v for k, v in os.environ.items() if k.upper() not in _LUNAR_ENV}
    tmp = ROOT / "cache" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env.update({"TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp)})
    return env


def clean_dir(value: Any) -> str:
    """A path value as the form sends it: a string, possibly blank."""
    return "" if value is None else str(value).strip()


def runs_root(train_dir: Any) -> Path:
    """The folder that holds run folders for ``train_dir``.

    With no train folder there is nothing to hang ``_runs`` off, so the
    legacy folder stands in. That only happens when the form is incomplete,
    which the builder reports as an error before anything is written.
    """
    raw = clean_dir(train_dir)
    if not raw:
        return LEGACY_RUNS_DIR
    return Path(raw).expanduser() / RUNS_FOLDER


def sample_root(train_dir: Any) -> Path | None:
    """Where sd-scripts puts sample images for a run in ``train_dir``."""
    raw = clean_dir(train_dir)
    if not raw:
        return None
    return Path(raw).expanduser() / SAMPLE_FOLDER
