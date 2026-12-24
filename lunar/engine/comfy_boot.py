"""Bring the vendored ComfyUI core up, on Lunar's terms.

Comfy configures itself from a module-level ``argparse`` namespace and from a
module-level path table, both of which are read at *import* time by the
modules that matter (``comfy.model_management`` picks the VRAM strategy,
``folder_paths`` decides where models and temp files live and creates
directories on the spot). So the order here is not stylistic:

1. redirect every cache into the root (``lunar.core.env``),
2. put ``vendor/comfyui`` on ``sys.path``,
3. import ``comfy.cli_args`` and rewrite ``args``,
4. import ``folder_paths`` and rewrite every path,
5. only then import ``comfy.model_management``.

Nothing outside ``lunar.engine`` should import comfy directly; call
:func:`boot` and use what it hands back.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

from ..core import paths
from ..core.env import setup_env
from ..core.log import get_logger
from ..core.settings import get_settings

log = get_logger(__name__)

#: VRAM at or above this (bytes) gets comfy's --highvram: models stay resident
#: on the GPU between generations instead of being shuffled back to RAM.
HIGHVRAM_THRESHOLD = 20 * 1024**3

_booted: dict[str, Any] | None = None
_lock = threading.RLock()


def vendor_path() -> str:
    return str(paths.VENDOR_DIR / "comfyui")


def is_booted() -> bool:
    return _booted is not None


def boot_info() -> dict[str, Any]:
    """What :func:`boot` decided. Empty until it has run."""
    return dict(_booted or {})


# ---------------------------------------------------------------------------
# hardware
# ---------------------------------------------------------------------------
def _probe_device() -> dict[str, Any]:
    """Total VRAM and capability, before comfy gets a say."""
    info: dict[str, Any] = {"cuda": False, "vram_total": 0, "device_name": None}
    try:
        import torch
    except Exception:  # pragma: no cover - torch is a hard dependency
        return info
    if not torch.cuda.is_available():
        return info
    properties = torch.cuda.get_device_properties(0)
    info.update(
        cuda=True,
        vram_total=int(properties.total_memory),
        device_name=torch.cuda.get_device_name(0),
        capability="sm_{}{}".format(*torch.cuda.get_device_capability(0)),
        bf16=bool(torch.cuda.is_bf16_supported()),
    )
    return info


def _sage_available() -> bool:
    """SageAttention is never a dependency; we use it only if it is there."""
    try:
        import importlib.util

        return importlib.util.find_spec("sageattention") is not None
    except Exception:  # pragma: no cover
        return False


def choose_vram_mode(vram_total: int, configured: str = "auto") -> str:
    configured = (configured or "auto").strip().lower()
    if configured in {"high", "normal", "low", "novram", "cpu"}:
        return configured
    if vram_total >= HIGHVRAM_THRESHOLD:
        return "high"
    return "normal"


def choose_reserve_vram(
    vram_total: int, configured: float = 1.5, cap_gb: float = 0.0
) -> float:
    """How much VRAM comfy must leave alone, in GB.

    comfy plans every load against ``get_free_memory`` minus this reserve, and
    it is the *only* headroom number comfy reads. ``performance.max_vram_gb``
    is enforced with ``set_per_process_memory_fraction``, which comfy cannot
    see at all, so a cap on its own just moves the failure: comfy decides a
    model fits, torch refuses the allocation. Raising the reserve by exactly
    the part of the card the cap puts out of reach keeps the two agreeing.
    """
    base = max(0.0, float(configured or 0.0))
    total_gb = float(vram_total) / 1024**3
    if cap_gb and cap_gb > 0 and total_gb > cap_gb:
        return round(total_gb - cap_gb + base, 3)
    return round(base, 3)


def choose_attention(configured: str = "auto") -> str:
    configured = (configured or "auto").strip().lower()
    if configured == "sage":
        if _sage_available():
            return "sage"
        log.warning("attention=sage requested but sageattention is not installed; using sdpa")
        return "sdpa"
    if configured == "auto" and _sage_available():
        return "sage"
    return "sdpa"


# ---------------------------------------------------------------------------
# boot
# ---------------------------------------------------------------------------
def boot(force: bool = False) -> dict[str, Any]:
    """Configure and import the vendored comfy core. Idempotent."""
    global _booted
    with _lock:
        if _booted is not None and not force:
            return dict(_booted)

        setup_env()

        root = vendor_path()
        if not os.path.isdir(root):
            raise RuntimeError(
                f"vendored ComfyUI is missing at {root} "
                "(run: python vendor/update_comfy.py <tag>)"
            )
        if root not in sys.path:
            sys.path.insert(0, root)

        settings = get_settings()
        device = _probe_device()

        # -- 1. comfy's argparse namespace, before anything reads it --------
        import comfy.options  # noqa: PLC0415

        comfy.options.enable_args_parsing(False)  # never look at OUR argv
        from comfy.cli_args import args  # noqa: PLC0415

        comfy_home = paths.CACHE_DIR / "comfy"
        (comfy_home / "input").mkdir(parents=True, exist_ok=True)
        args.base_directory = str(comfy_home)
        args.output_directory = str(paths.OUTPUTS_DIR)
        args.temp_directory = str(paths.TMP_DIR / "comfy")
        args.input_directory = str(comfy_home / "input")
        args.user_directory = str(comfy_home / "user")

        # Nothing here may reach the network or phone home.
        args.disable_api_nodes = True
        args.disable_all_custom_nodes = True
        args.enable_manager = False
        args.disable_manager_ui = True
        args.enable_assets = False
        args.enable_asset_hashing = False
        args.auto_launch = False
        args.disable_auto_launch = True

        vram_mode = choose_vram_mode(
            device["vram_total"], settings.get_str("performance.vram_mode", "auto")
        )
        args.highvram = vram_mode == "high"
        args.lowvram = vram_mode == "low"
        args.novram = vram_mode == "novram"
        args.cpu = vram_mode == "cpu"

        reserve_vram = choose_reserve_vram(
            device["vram_total"],
            settings.get_float("performance.reserve_vram_gb", 1.5),
            settings.get_float("performance.max_vram_gb", 0.0),
        )
        # Read once at model_management import time, which has not happened
        # yet -- see the module docstring for why the order matters.
        args.reserve_vram = reserve_vram

        attention = choose_attention(settings.get_str("performance.attention", "auto"))
        args.use_pytorch_cross_attention = attention == "sdpa"
        args.use_sage_attention = attention == "sage"

        if settings.get_bool("performance.channels_last", False):
            args.force_channels_last = True

        # comfy's --fast switches. cli_args has already turned args.fast into
        # a set at import, so these add to whatever it holds.
        from comfy.cli_args import PerformanceFeature  # noqa: PLC0415

        if settings.get_bool("performance.fast_fp8_matmul", False):
            args.fast.add(PerformanceFeature.Fp8MatrixMultiplication)
        if settings.get_bool("performance.fast_fp16_accumulation", False):
            args.fast.add(PerformanceFeature.Fp16Accumulation)

        weight_dtype = _apply_weight_dtype(args, settings, device)

        # -- 2. the path table ----------------------------------------------
        import folder_paths  # noqa: PLC0415

        _redirect_folder_paths(folder_paths)

        # -- 3. the engine itself --------------------------------------------
        import comfy.model_management as mm  # noqa: PLC0415

        _booted = {
            "vendor": root,
            "vram_mode": vram_mode,
            "reserve_vram_gb": reserve_vram,
            "attention": attention,
            "weight_dtype": weight_dtype,
            "device": str(mm.get_torch_device()),
            "device_name": device.get("device_name"),
            "vram_total": device["vram_total"],
            "capability": device.get("capability"),
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        }
        log.info(
            "comfy booted: %s, %.1f GB, vram=%s reserve=%.2f GB attention=%s weights=%s",
            device.get("device_name") or "cpu",
            device["vram_total"] / 1024**3,
            vram_mode,
            reserve_vram,
            attention,
            weight_dtype,
        )
        return dict(_booted)


def _apply_weight_dtype(args, settings, device: dict[str, Any]) -> str:
    """Translate ``performance.weight_dtype`` into comfy's fp flags.

    ``auto`` is what A1111/Forge users expect on an SDXL card: fp16 UNet, fp16
    text encoders, and a bf16 VAE where the GPU supports it -- SDXL's VAE
    overflows fp16 on some images and produces black output, and bf16 has the
    range to avoid that without the cost of fp32.
    """
    choice = settings.get_str("performance.weight_dtype", "auto").strip().lower()

    if choice == "fp16":
        args.fp16_unet = True
    elif choice == "bf16":
        args.bf16_unet = True
    elif choice in {"fp8", "fp8_e4m3fn"}:
        args.fp8_e4m3fn_unet = True
        choice = "fp8_e4m3fn"
    elif choice == "fp8_e5m2":
        args.fp8_e5m2_unet = True
    else:
        choice = "auto"
        args.fp16_unet = True

    vae_choice = settings.get_str("performance.vae_dtype", "auto").strip().lower()
    if vae_choice == "fp32":
        args.fp32_vae = True
    elif vae_choice == "fp16":
        args.fp16_vae = True
    elif vae_choice == "bf16":
        args.bf16_vae = True
    elif device.get("bf16"):
        args.bf16_vae = True

    if not args.fp32_text_enc and not args.bf16_text_enc and not args.fp8_e4m3fn_text_enc:
        args.fp16_text_enc = True

    return choice


#: comfy folder name -> the Lunar model kind that supplies its directories
COMFY_FOLDER_KINDS = {
    "checkpoints": "checkpoints",
    "diffusion_models": "diffusion_models",
    "text_encoders": "text_encoders",
    "loras": "lora",
    "vae": "vae",
    "embeddings": "embeddings",
    "upscale_models": "upscale",
    "vae_approx": "taesd",
}


def _escaping_folders(folder_names_and_paths, internal_names) -> list:
    """Lunar-managed comfy folders that ended up outside the project root.

    Only the internal catch-all folders are checked. The folders behind the
    user's own path settings are deliberately exempt: an absolute path, on
    another drive if the user wants, is a supported configuration, while an
    internal folder landing outside the root is a redirect bug.
    """
    return [
        (name, directory)
        for name, (directories, _) in folder_names_and_paths.items()
        if name in internal_names
        for directory in directories
        if not paths.is_inside_root(directory)
    ]


def _redirect_folder_paths(folder_paths) -> None:
    """Point every comfy folder at a Lunar directory."""
    from . import models

    for name, kind in COMFY_FOLDER_KINDS.items():
        directories = models.folders(kind)
        directories[0].mkdir(parents=True, exist_ok=True)
        extensions = folder_paths.folder_names_and_paths.get(name, (None, set()))[1]
        folder_paths.folder_names_and_paths[name] = (
            [str(directory) for directory in directories],
            extensions,
        )

    # Everything we did not name explicitly still has to land in the root.
    comfy_models = paths.CACHE_DIR / "comfy" / "models"
    internal: set[str] = set()
    for name, (directories, extensions) in list(
        folder_paths.folder_names_and_paths.items()
    ):
        if name in COMFY_FOLDER_KINDS:
            continue
        folder_paths.folder_names_and_paths[name] = (
            [str(comfy_models / name)],
            extensions,
        )
        internal.add(name)

    folder_paths.output_directory = str(paths.OUTPUTS_DIR)
    folder_paths.temp_directory = str(paths.TMP_DIR / "comfy")
    folder_paths.input_directory = str(paths.CACHE_DIR / "comfy" / "input")
    folder_paths.user_directory = str(paths.CACHE_DIR / "comfy" / "user")
    for directory in (
        folder_paths.output_directory,
        folder_paths.temp_directory,
        folder_paths.input_directory,
        folder_paths.user_directory,
    ):
        os.makedirs(directory, exist_ok=True)

    escapes = _escaping_folders(folder_paths.folder_names_and_paths, internal)
    if escapes:  # pragma: no cover - a redirect bug, not a user state
        raise RuntimeError(f"comfy folder escapes the Lunar root: {escapes}")
