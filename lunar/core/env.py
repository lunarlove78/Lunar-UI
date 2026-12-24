"""Environment isolation.

Every cache, temp and config directory that any of our dependencies might
write to is redirected into the project root. This module must run *before*
torch (or anything that touches a cache) is imported, so it is the very first
call in ``launch.py``, in the server process and in the worker process.
"""

from __future__ import annotations

import os
import sys

from . import paths

#: env vars that are always forced to an in-root directory.
_CACHE_VARS: dict[str, str] = {
    # temp
    "TMP": str(paths.TMP_DIR),
    "TEMP": str(paths.TMP_DIR),
    "TMPDIR": str(paths.TMP_DIR),
    # generic XDG
    "XDG_CACHE_HOME": str(paths.CACHE_DIR),
    "XDG_CONFIG_HOME": str(paths.CONFIG_DIR),
    "XDG_DATA_HOME": str(paths.CACHE_DIR),
    # huggingface
    "HF_HOME": str(paths.HF_CACHE_DIR),
    "HF_HUB_CACHE": str(paths.HF_CACHE_DIR / "hub"),
    "HUGGINGFACE_HUB_CACHE": str(paths.HF_CACHE_DIR / "hub"),
    "TRANSFORMERS_CACHE": str(paths.HF_CACHE_DIR / "transformers"),
    # torch
    "TORCH_HOME": str(paths.TORCH_CACHE_DIR),
    "TORCH_EXTENSIONS_DIR": str(paths.TORCH_CACHE_DIR / "extensions"),
    "PYTORCH_KERNEL_CACHE_PATH": str(paths.TORCH_CACHE_DIR / "kernels"),
    "TORCHINDUCTOR_CACHE_DIR": str(paths.INDUCTOR_CACHE_DIR),
    # triton / cuda / numba / matplotlib
    "TRITON_CACHE_DIR": str(paths.TRITON_CACHE_DIR),
    "CUDA_CACHE_PATH": str(paths.CUDA_CACHE_DIR),
    "NUMBA_CACHE_DIR": str(paths.NUMBA_CACHE_DIR),
    "MPLCONFIGDIR": str(paths.MPL_CACHE_DIR),
    # packaging tools
    "PIP_CACHE_DIR": str(paths.PIP_CACHE_DIR),
    "UV_CACHE_DIR": str(paths.UV_CACHE_DIR),
    "UV_PYTHON_INSTALL_DIR": str(paths.RUNTIME_DIR / "python"),
    "UV_TOOL_DIR": str(paths.RUNTIME_DIR / "uv-tools"),
    "UV_PROJECT_ENVIRONMENT": str(paths.VENV_DIR),
}

def default_alloc_conf() -> str:
    """The ``PYTORCH_CUDA_ALLOC_CONF`` Lunar uses when the user has no opinion.

    Both settings fight the same problem -- a WebUI loads and unloads multi-GB
    models constantly, and the caching allocator fragments if left alone -- but
    ``expandable_segments`` is a Linux-only feature. On Windows torch prints
    ``expandable_segments not supported on this platform`` and ignores it, so
    we ask for cudaMallocAsync instead, which *is* supported there and hands
    freed blocks back to the driver.
    """
    if sys.platform == "win32":
        return "backend:cudaMallocAsync"
    return "expandable_segments:True"


#: env vars we only provide a default for; the user may override them.
_SOFT_DEFAULTS: dict[str, str] = {
    # Must be set before torch is imported.
    "PYTORCH_CUDA_ALLOC_CONF": default_alloc_conf(),
}

def _configured_alloc_conf() -> str:
    """``performance.cuda_alloc_conf`` if the user set it, else the default.

    ``auto`` (the shipped value) means :func:`default_alloc_conf`; ``native``
    means "say nothing and let torch use its own caching allocator".
    """
    try:
        from .settings import get_settings

        choice = get_settings().get_str("performance.cuda_alloc_conf", "auto").strip()
    except Exception:  # pragma: no cover - settings must never block startup
        choice = "auto"
    if not choice or choice.lower() == "auto":
        return default_alloc_conf()
    if choice.lower() == "native":
        return ""
    return choice


_done = False


def setup_env(force: bool = False) -> dict[str, str]:
    """Redirect every cache/temp location into the project root.

    Idempotent: repeated calls are cheap no-ops unless ``force`` is set.
    Returns the mapping of variables that are now in effect.
    """
    global _done
    if _done and not force:
        return {k: os.environ[k] for k in _CACHE_VARS if k in os.environ}

    paths.ensure_dirs()

    _SOFT_DEFAULTS["PYTORCH_CUDA_ALLOC_CONF"] = _configured_alloc_conf()

    for key, value in _CACHE_VARS.items():
        os.environ[key] = value

    for key, value in _SOFT_DEFAULTS.items():
        if value:
            os.environ.setdefault(key, value)

    # The cache subdirectories referenced above are created lazily by their
    # owners, but creating them up front avoids first-run races.
    for key in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE", "TORCH_EXTENSIONS_DIR",
                "PYTORCH_KERNEL_CACHE_PATH"):
        try:
            os.makedirs(os.environ[key], exist_ok=True)
        except OSError:  # pragma: no cover - non fatal
            pass

    _done = True
    return {k: os.environ[k] for k in _CACHE_VARS}


def cache_var_names() -> tuple[str, ...]:
    """Names of every environment variable :func:`setup_env` controls."""
    return tuple(_CACHE_VARS)
