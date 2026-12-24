"""Build throwaway SDXL checkpoints with random weights, for the GPU tests.

Downloading a real 6 GB checkpoint is not something a test suite should do,
and a tiny toy model would not exercise the code paths that matter (SDXL's
dual text encoder, the 2816-channel ADM conditioning, the v-prediction
branch). So we build a **structurally real, numerically meaningless** SDXL:
every tensor is the right name, shape and dtype, and full of noise.

The images are garbage. That is fine -- these tests check that sampling runs,
is deterministic, respects seeds, hires-upscales, switches checkpoints,
applies LoRAs and recovers from OOM. None of that needs the model to have
been trained.

Run it directly to (re)create the files:

    python tests/make_test_models.py [--out tmp/test_models]

The UNet config is not hardcoded: a fingerprint state dict is handed to
comfy's own ``model_config_from_diffusers_unet``, so re-vendoring a new
ComfyUI tag picks up whatever config that tag says SDXL is.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "tmp" / "test_models"

BASE_NAME = "lunar-test-sdxl-eps.safetensors"
VPRED_NAME = "lunar-test-sdxl-vpred.safetensors"
LORA_NAME = "lunar-test-lora.safetensors"


def _fingerprint_state_dict():
    """The smallest diffusers-shaped dict comfy will identify as SDXL.

    ``unet_config_from_diffusers_unet`` looks at exactly four things: the
    shape of ``conv_in.weight``, the shape of the ADM embedding, the number
    of down blocks / attentions / transformer blocks, and the cross-attention
    dimension. Providing only those is enough to get the real config back.
    """
    import torch

    def zeros(*shape):
        return torch.zeros(shape)

    state: dict[str, "torch.Tensor"] = {
        "conv_in.weight": zeros(320, 4, 3, 3),
        "add_embedding.linear_1.weight": zeros(1280, 2816),
    }
    # down_blocks.0: no attention, 2 resnets -> transformer depth 0, 0
    for index in range(2):
        state[f"down_blocks.0.resnets.{index}.norm1.weight"] = zeros(320)
    # down_blocks.1: 2 attentions x 2 transformer blocks -> 2, 2
    # down_blocks.2: 2 attentions x 10 transformer blocks -> 10, 10
    for block, depth in ((1, 2), (2, 10)):
        for attention in range(2):
            for transformer in range(depth):
                prefix = (
                    f"down_blocks.{block}.attentions.{attention}"
                    f".transformer_blocks.{transformer}"
                )
                state[f"{prefix}.norm1.weight"] = zeros(640)
            state[
                f"down_blocks.{block}.attentions.{attention}"
                ".transformer_blocks.0.attn2.to_k.weight"
            ] = zeros(640, 2048)
    return state


def sdxl_config():
    """A live ``comfy.supported_models.SDXL`` instance, fully configured."""
    import comfy.model_detection

    config = comfy.model_detection.model_config_from_diffusers_unet(
        _fingerprint_state_dict()
    )
    if config is None:  # pragma: no cover - only if upstream changes SDXL
        raise RuntimeError(
            "comfy no longer recognises this fingerprint as SDXL; "
            "check comfy/model_detection.py at the vendored tag"
        )
    return config


def _randomise(module, scale: float = 0.02) -> None:
    """Fill every parameter and buffer with small noise.

    Small on purpose: a randomly initialised UNet fed N(0, 1) weights
    produces inf/NaN within a couple of layers, and a test that dies on NaN
    tells you nothing about the sampler.
    """
    import torch

    with torch.no_grad():
        for tensor in list(module.parameters()) + list(module.buffers()):
            if not torch.is_floating_point(tensor):
                continue
            tensor.normal_(mean=0.0, std=scale)


def build_checkpoint(path: Path, v_pred: bool = False, ztsnr: bool = False) -> Path:
    """Write one full-size SDXL checkpoint in original (A1111) key format."""
    import torch

    import comfy.model_base
    import comfy.model_management
    import comfy.model_patcher
    import comfy.sd

    started = time.time()
    config = sdxl_config()
    config.unet_config["dtype"] = torch.float16

    marker_sd = {}
    if v_pred:
        marker_sd["v_pred"] = torch.tensor([])
    if ztsnr:
        marker_sd["ztsnr"] = torch.tensor([])

    print(f"[models] building UNet ({'v-pred' if v_pred else 'eps'}) ...")
    model = config.get_model(marker_sd, device=torch.device("cpu"))
    _randomise(model.diffusion_model)
    model = model.to(torch.float16)

    patcher = comfy.model_patcher.ModelPatcher(
        model,
        load_device=torch.device("cpu"),
        offload_device=torch.device("cpu"),
    )

    print("[models] building text encoders ...")
    clip_target = config.clip_target()
    clip = comfy.sd.CLIP(
        target=clip_target,
        embedding_directory=None,
        model_options={
            "initial_device": torch.device("cpu"),
            "load_device": torch.device("cpu"),
            "offload_device": torch.device("cpu"),
            "dtype": torch.float16,
        },
    )
    _randomise(clip.cond_stage_model, scale=0.01)

    print("[models] building VAE ...")
    vae = _random_vae()

    extra = dict(marker_sd)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[models] saving {path.name} ...")
    comfy.sd.save_checkpoint(
        str(path), patcher, clip=clip, vae=vae, extra_keys=extra
    )
    size = path.stat().st_size / 1e9
    print(f"[models] {path.name}: {size:.2f} GB in {time.time() - started:.0f}s")

    del patcher, clip, vae, model
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache(force=True)
    return path


def _random_vae():
    """A standard SD/SDXL AutoencoderKL with random weights."""
    import torch

    import comfy.sd
    from comfy.ldm.models.autoencoder import AutoencodingEngine

    config = {
        "double_z": True,
        "z_channels": 4,
        "resolution": 256,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
    }
    engine = AutoencodingEngine(
        regularizer_config={
            "target": "comfy.ldm.models.autoencoder.DiagonalGaussianRegularizer"
        },
        encoder_config={
            "target": "comfy.ldm.modules.diffusionmodules.model.Encoder",
            "params": config,
        },
        decoder_config={
            "target": "comfy.ldm.modules.diffusionmodules.model.Decoder",
            "params": config,
        },
    )
    _randomise(engine, scale=0.02)
    state = {k: v.to(torch.float16) for k, v in engine.state_dict().items()}
    return comfy.sd.VAE(sd=state)


def build_lora(path: Path, rank: int = 4) -> Path:
    """A tiny LoRA that targets real SDXL UNet and text-encoder keys.

    Only a handful of modules, because the point is to prove the
    extract -> resolve -> patch -> cache path works, not to change the image.
    """
    import torch

    import comfy.utils

    targets = {
        "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q": (640, 640),
        "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_k": (640, 640),
        "lora_unet_middle_block_1_transformer_blocks_0_attn1_to_q": (1280, 1280),
        "lora_te1_text_model_encoder_layers_0_self_attn_q_proj": (768, 768),
        "lora_te2_text_model_encoder_layers_0_self_attn_q_proj": (1280, 1280),
    }

    state: dict[str, "torch.Tensor"] = {}
    for name, (out_dim, in_dim) in targets.items():
        state[f"{name}.lora_down.weight"] = torch.randn(rank, in_dim) * 0.01
        state[f"{name}.lora_up.weight"] = torch.randn(out_dim, rank) * 0.01
        state[f"{name}.alpha"] = torch.tensor(float(rank))

    path.parent.mkdir(parents=True, exist_ok=True)
    comfy.utils.save_torch_file(state, str(path))
    print(f"[models] {path.name}: {path.stat().st_size / 1e6:.1f} MB")
    return path


def build_all(out_dir: Path) -> dict[str, Path]:
    from lunar.core.env import setup_env

    setup_env()
    from lunar.engine.comfy_boot import boot

    boot()

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "base": out_dir / BASE_NAME,
        "vpred": out_dir / VPRED_NAME,
        "lora": out_dir / LORA_NAME,
    }
    if not paths["base"].is_file():
        build_checkpoint(paths["base"], v_pred=False)
    if not paths["vpred"].is_file():
        build_checkpoint(paths["vpred"], v_pred=True, ztsnr=True)
    if not paths["lora"].is_file():
        build_lora(paths["lora"])
    return paths


def remove_all(out_dir: Path) -> int:
    removed = 0
    for name in (BASE_NAME, VPRED_NAME, LORA_NAME):
        path = out_dir / name
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--clean", action="store_true", help="delete them again")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    if args.clean:
        print(f"[models] removed {remove_all(out_dir)} file(s)")
        return 0

    for key, path in build_all(out_dir).items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
