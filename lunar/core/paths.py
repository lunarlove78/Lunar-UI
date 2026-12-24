"""Single source of truth for every directory Lunar uses.

Hard rule: Lunar never writes outside the project root. Every path exposed
here is resolved relative to :data:`ROOT`, which is the directory containing
``RunLunarMaster.bat``.
"""

from __future__ import annotations

import os
from pathlib import Path

# lunar/core/paths.py -> lunar/core -> lunar -> <root>
ROOT: Path = Path(__file__).resolve().parents[2]

# --- top level -------------------------------------------------------------
CONFIG_DIR: Path = ROOT / "config"
LUNAR_DIR: Path = ROOT / "lunar"
PLUGINS_DIR: Path = ROOT / "plugins"
VENDOR_DIR: Path = ROOT / "vendor"
WEB_DIR: Path = ROOT / "web"
WEB_DIST: Path = WEB_DIR / "dist"
TESTS_DIR: Path = ROOT / "tests"

# --- runtime (never committed) ---------------------------------------------
RUNTIME_DIR: Path = ROOT / ".runtime"
VENV_DIR: Path = ROOT / ".venv"
TMP_DIR: Path = ROOT / "tmp"
LOGS_DIR: Path = ROOT / "logs"
CACHE_DIR: Path = ROOT / "cache"
OUTPUTS_DIR: Path = ROOT / "outputs"
#: Pictures kept with "Save as template" in the Browser. Created by the first one.
TEMPLATES_DIR: Path = ROOT / "templates"
#: Indexes and other derived data Lunar builds for itself. Never user content:
#: everything here can be deleted and will be rebuilt on the next scan.
DATA_DIR: Path = ROOT / "data"

# --- image browser ---------------------------------------------------------
BROWSER_DIR: Path = DATA_DIR / "browser"
BROWSER_DB_FILE: Path = BROWSER_DIR / "index.db"
BROWSER_THUMBS_DIR: Path = BROWSER_DIR / "thumbs"

# --- caches, all inside the root -------------------------------------------
HF_CACHE_DIR: Path = CACHE_DIR / "huggingface"
TORCH_CACHE_DIR: Path = CACHE_DIR / "torch"
TRITON_CACHE_DIR: Path = CACHE_DIR / "triton"
INDUCTOR_CACHE_DIR: Path = CACHE_DIR / "inductor"
CUDA_CACHE_DIR: Path = CACHE_DIR / "cuda"
MPL_CACHE_DIR: Path = CACHE_DIR / "matplotlib"
NUMBA_CACHE_DIR: Path = CACHE_DIR / "numba"
PIP_CACHE_DIR: Path = CACHE_DIR / "pip"
UV_CACHE_DIR: Path = RUNTIME_DIR / "uv-cache"

# --- models ----------------------------------------------------------------
MODELS_DIR: Path = ROOT / "models"
CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"
LORA_DIR: Path = MODELS_DIR / "lora"
VAE_DIR: Path = MODELS_DIR / "vae"
EMBEDDINGS_DIR: Path = MODELS_DIR / "embeddings"
UPSCALE_DIR: Path = MODELS_DIR / "upscale"
TAESD_DIR: Path = MODELS_DIR / "taesd"
#: booru tag dumps for the prompt autocomplete. Read-only as far as Lunar is
#: concerned: the user drops CSVs in, nothing here ever writes one.
TAGS_DIR: Path = MODELS_DIR / "tags"
#: the Tagger's models, one subfolder per backend. Deliberately *not* in
#: RUNTIME_DIRS: it is created when a tagger model is first downloaded, so an
#: install that never opens the Tagger tab never grows the folder.
TAGGERS_DIR: Path = MODELS_DIR / "taggers"

# --- individual files ------------------------------------------------------
DEFAULTS_FILE: Path = CONFIG_DIR / "defaults.yaml"
USER_CONFIG_FILE: Path = CONFIG_DIR / "user.yaml"
LOG_FILE: Path = LOGS_DIR / "lunar.log"

#: Directories created on demand at startup.
RUNTIME_DIRS: tuple[Path, ...] = (
    RUNTIME_DIR,
    TMP_DIR,
    LOGS_DIR,
    CACHE_DIR,
    OUTPUTS_DIR,
    DATA_DIR,
    BROWSER_DIR,
    BROWSER_THUMBS_DIR,
    HF_CACHE_DIR,
    TORCH_CACHE_DIR,
    TRITON_CACHE_DIR,
    INDUCTOR_CACHE_DIR,
    CUDA_CACHE_DIR,
    MPL_CACHE_DIR,
    NUMBA_CACHE_DIR,
    PIP_CACHE_DIR,
    CONFIG_DIR,
    MODELS_DIR,
    CHECKPOINTS_DIR,
    LORA_DIR,
    VAE_DIR,
    EMBEDDINGS_DIR,
    UPSCALE_DIR,
    TAESD_DIR,
    TAGS_DIR,
    PLUGINS_DIR,
)


def ensure_dirs() -> None:
    """Create every runtime directory. Safe to call repeatedly."""
    for directory in RUNTIME_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def resolve(path: str | os.PathLike[str]) -> Path:
    """Resolve *path* against the project root when it is relative."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate


def is_inside_root(path: str | os.PathLike[str]) -> bool:
    """True when *path* lives inside the project root."""
    try:
        Path(path).resolve().relative_to(ROOT)
    except ValueError:
        return False
    return True
