"""SDXL (and SDXL v-prediction) options.

Scripts: ``sdxl_train_network.py`` (LoRA) and ``sdxl_train.py`` (fine-tune).
The ``sdxl_vpred_*`` modes use the same scripts with ``v_parameterization``
and ``zero_terminal_snr`` defaulted on.
"""

from __future__ import annotations

from .common import (
    SDXL_ALL,
    SDXL_FT,
    SDXL_LORA,
    Option,
    opt,
)

NETWORK_MODULE = "networks.lora"

# ---------------------------------------------------------------- Model

MODEL_OPTIONS: list[Option] = [
    opt("pretrained_model_name_or_path", flag="pretrained_model_name_or_path",
        type="path", default="", group="Model", modes=SDXL_ALL,
        help="SDXL base checkpoint (.safetensors) or a diffusers folder."),
    opt("vae", flag="vae", type="path", default=None, group="Model", modes=SDXL_ALL,
        help="Optional replacement VAE; leave empty to use the one in the checkpoint."),
    opt("no_half_vae", flag="no_half_vae", type="bool", default=True,
        group="Model", modes=SDXL_ALL,
        help="Run the VAE in fp32. Recommended for SDXL: an fp16 VAE produces NaNs."),
    opt("v_parameterization", flag="v_parameterization", type="bool", default=False,
        group="Model", modes=SDXL_ALL,
        help="Train with v-prediction. On by default for the v-pred modes."),
    opt("zero_terminal_snr", flag="zero_terminal_snr", type="bool", default=False,
        group="Model", modes=SDXL_ALL,
        help="Rescale the noise schedule to zero terminal SNR. Pairs with v-prediction."),
    opt("max_token_length", flag="max_token_length", type="int", default=None,
        group="Model", modes=SDXL_ALL, advanced=True,
        help="Caption token cap for the CLIP encoders. 150 or 225; empty means 75."),
]

# ---------------------------------------------------------------- Network

NETWORK_OPTIONS: list[Option] = [
    opt("network_dim", flag="network_dim", type="int", default=32,
        group="Network", modes=SDXL_LORA,
        help="LoRA rank. Higher means more capacity and a larger file."),
    opt("network_alpha", flag="network_alpha", type="float", default=16,
        group="Network", modes=SDXL_LORA,
        help="LoRA scaling; the effective scale is alpha/dim."),
    opt("network_dropout", flag="network_dropout", type="float", default=None,
        group="Network", modes=SDXL_LORA,
        help="Drop whole LoRA neurons with this probability."),
    opt("network_weights", flag="network_weights", type="path", default=None,
        group="Network", modes=SDXL_LORA,
        help="Continue training from this existing LoRA file."),
    opt("dim_from_weights", flag="dim_from_weights", type="bool", default=False,
        group="Network", modes=SDXL_LORA, advanced=True,
        help="Take the rank from network_weights instead of network_dim."),
    opt("network_train_unet_only", flag="network_train_unet_only", type="bool", default=False,
        group="Network", modes=SDXL_LORA,
        help="Train only the U-Net. Required if you cache text-encoder outputs."),
    opt("network_train_text_encoder_only", flag="network_train_text_encoder_only",
        type="bool", default=False, group="Network", modes=SDXL_LORA, advanced=True,
        help="Train only the text encoders."),
    opt("scale_weight_norms", flag="scale_weight_norms", type="float", default=None,
        group="Network", modes=SDXL_LORA, advanced=True,
        help="Clip each LoRA module's weight norm to this value."),
    opt("training_comment", flag="training_comment", type="str", default=None,
        group="Saving", modes=SDXL_LORA, advanced=True,
        help="Free-text comment stored in the LoRA metadata."),
    # --- passed through --network_args ---
    opt("conv_dim", flag="conv_dim", type="int", default=None, emit="network_args",
        group="Network", modes=SDXL_LORA, advanced=True,
        help="Rank for conv layers (LoCon-style). Empty leaves conv layers untouched."),
    opt("conv_alpha", flag="conv_alpha", type="float", default=None, emit="network_args",
        group="Network", modes=SDXL_LORA, advanced=True,
        help="Alpha for conv layers."),
    opt("rank_dropout", flag="rank_dropout", type="float", default=None, emit="network_args",
        group="Network", modes=SDXL_LORA, advanced=True,
        help="Drop individual ranks with this probability."),
    opt("module_dropout", flag="module_dropout", type="float", default=None, emit="network_args",
        group="Network", modes=SDXL_LORA, advanced=True,
        help="Skip whole LoRA modules with this probability."),
    opt("loraplus_lr_ratio", flag="loraplus_lr_ratio", type="float", default=None,
        emit="network_args", group="Network", modes=SDXL_LORA, advanced=True,
        help="LoRA+ : multiply the up-weight learning rate by this ratio."),
    opt("loraplus_unet_lr_ratio", flag="loraplus_unet_lr_ratio", type="float", default=None,
        emit="network_args", group="Network", modes=SDXL_LORA, advanced=True,
        help="LoRA+ ratio for the U-Net only."),
    opt("loraplus_text_encoder_lr_ratio", flag="loraplus_text_encoder_lr_ratio",
        type="float", default=None, emit="network_args", group="Network",
        modes=SDXL_LORA, advanced=True,
        help="LoRA+ ratio for the text encoders only."),
]

# ---------------------------------------------------------------- Optimizer

OPTIMIZER_OPTIONS: list[Option] = [
    opt("unet_lr", flag="unet_lr", type="float", default=None,
        group="Optimizer", modes=SDXL_LORA,
        help="Learning rate for the U-Net; empty falls back to learning_rate."),
    opt("text_encoder_lr", flag="text_encoder_lr", type="float", default=None,
        group="Optimizer", modes=SDXL_LORA,
        help="Learning rate for the text encoders; empty falls back to learning_rate."),
    opt("train_text_encoder", flag="train_text_encoder", type="bool", default=False,
        group="Optimizer", modes=SDXL_FT,
        help="Also fine-tune the text encoders, not just the U-Net."),
    opt("learning_rate_te1", flag="learning_rate_te1", type="float", default=None,
        group="Optimizer", modes=SDXL_FT, advanced=True,
        help="Learning rate for text encoder 1 (needs train_text_encoder)."),
    opt("learning_rate_te2", flag="learning_rate_te2", type="float", default=None,
        group="Optimizer", modes=SDXL_FT, advanced=True,
        help="Learning rate for text encoder 2 (needs train_text_encoder)."),
    opt("block_lr", flag="block_lr", type="str", default=None,
        group="Optimizer", modes=SDXL_FT, advanced=True,
        help="23 comma-separated learning rates, one per U-Net block."),
]

# ---------------------------------------------------------------- Memory & Speed

MEMORY_OPTIONS: list[Option] = [
    opt("attention", flag=None, type="choice", default="sdpa",
        choices=("sdpa", "xformers", "mem_eff_attn"), emit="ui",
        group="Memory & Speed", modes=SDXL_ALL,
        help="Attention backend. sdpa is the built-in PyTorch one and needs no extras."),
    opt("fused_backward_pass", flag="fused_backward_pass", type="bool", default=False,
        group="Memory & Speed", modes=SDXL_ALL,
        help="Fuse the optimizer step into backward. Adafactor only, no grad accumulation."),
    opt("torch_compile", flag="torch_compile", type="bool", default=False,
        group="Memory & Speed", modes=SDXL_ALL, advanced=True,
        help="Compile the model with torch.compile. Slow first step, faster afterwards."),
    opt("dynamo_backend", flag="dynamo_backend", type="choice", default=None,
        choices=("NO", "EAGER", "AOT_EAGER", "INDUCTOR", "NVFUSER", "CUDAGRAPHS"),
        group="Memory & Speed", modes=SDXL_ALL, advanced=True,
        help="torch.compile backend; only used with torch_compile."),
    opt("fp8_base", flag="fp8_base", type="bool", default=False,
        group="Memory & Speed", modes=SDXL_ALL, advanced=True,
        help="Keep the frozen base model in fp8 to save VRAM."),
]

# ---------------------------------------------------------------- Samples

SAMPLE_OPTIONS: list[Option] = [
    opt("sample_sampler", flag="sample_sampler", type="choice", default="euler_a",
        choices=("ddim", "pndm", "lms", "euler", "euler_a", "heun", "dpm_2",
                 "dpm_2_a", "dpmsolver", "dpmsolver++", "dpmsingle", "k_lms",
                 "k_euler", "k_euler_a", "k_dpm_2", "k_dpm_2_a"),
        group="Samples", modes=SDXL_ALL,
        help="Sampler used for preview images."),
]


def options() -> list[Option]:
    return [
        *MODEL_OPTIONS,
        *NETWORK_OPTIONS,
        *OPTIMIZER_OPTIONS,
        *MEMORY_OPTIONS,
        *SAMPLE_OPTIONS,
    ]


# Mode definitions contributed by this family.
MODES = {
    "sdxl_lora": {
        "id": "sdxl_lora",
        "label": "SDXL - LoRA",
        "family": "sdxl",
        "kind": "lora",
        "script": "sdxl_train_network.py",
        "network_module": NETWORK_MODULE,
        "defaults": {},
    },
    "sdxl_finetune": {
        "id": "sdxl_finetune",
        "label": "SDXL - Fine-tune",
        "family": "sdxl",
        "kind": "finetune",
        "script": "sdxl_train.py",
        "network_module": None,
        "defaults": {},
    },
    "sdxl_vpred_lora": {
        "id": "sdxl_vpred_lora",
        "label": "SDXL v-pred - LoRA",
        "family": "sdxl",
        "kind": "lora",
        "script": "sdxl_train_network.py",
        "network_module": NETWORK_MODULE,
        "defaults": {"v_parameterization": True, "zero_terminal_snr": True},
    },
    "sdxl_vpred_finetune": {
        "id": "sdxl_vpred_finetune",
        "label": "SDXL v-pred - Fine-tune",
        "family": "sdxl",
        "kind": "finetune",
        "script": "sdxl_train.py",
        "network_module": None,
        "defaults": {"v_parameterization": True, "zero_terminal_snr": True},
    },
}
