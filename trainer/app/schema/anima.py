"""Anima options.

Scripts: ``anima_train_network.py`` (LoRA) and ``anima_train.py`` (fine-tune).
Anima is a flow-matching model with a Qwen3 text encoder and an LLM adapter,
so its optimizer and loss knobs differ substantially from SDXL's.
"""

from __future__ import annotations

from .common import (
    ANIMA_ALL,
    ANIMA_FT,
    ANIMA_LORA,
    Option,
    opt,
)

NETWORK_MODULE = "networks.lora_anima"

MAX_BLOCKS_TO_SWAP = 26

ATTN_MODES = ("torch", "sdpa", "xformers", "flash", "sageattn")
TIMESTEP_SAMPLING = ("sigma", "uniform", "sigmoid", "shift", "flux_shift")
WEIGHTING_SCHEMES = ("sigma_sqrt", "logit_normal", "mode", "cosmap", "none", "uniform")
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune",
                 "max-autotune-no-cudagraphs")

# ---------------------------------------------------------------- Model

MODEL_OPTIONS: list[Option] = [
    opt("pretrained_model_name_or_path", flag="pretrained_model_name_or_path",
        type="path", default="", group="Model", modes=ANIMA_ALL,
        help="Anima DiT checkpoint (.safetensors)."),
    opt("qwen3", flag="qwen3", type="path", default="", group="Model", modes=ANIMA_ALL,
        help="Qwen3 text-encoder weights."),
    opt("vae", flag="vae", type="path", default="", group="Model", modes=ANIMA_ALL,
        help="Anima VAE weights."),
    opt("llm_adapter_path", flag="llm_adapter_path", type="path", default=None,
        group="Model", modes=ANIMA_ALL,
        help="LLM adapter weights that bridge Qwen3 to the DiT."),
    opt("t5_tokenizer_path", flag="t5_tokenizer_path", type="path", default=None,
        group="Model", modes=ANIMA_ALL, advanced=True,
        help="Local T5 tokenizer folder; empty downloads it."),
    opt("qwen3_max_token_length", flag="qwen3_max_token_length", type="int", default=None,
        group="Model", modes=ANIMA_ALL, advanced=True,
        help="Caption token cap for Qwen3."),
    opt("t5_max_token_length", flag="t5_max_token_length", type="int", default=None,
        group="Model", modes=ANIMA_ALL, advanced=True,
        help="Caption token cap for T5."),
]

# ---------------------------------------------------------------- Network

NETWORK_OPTIONS: list[Option] = [
    opt("network_dim", flag="network_dim", type="int", default=16,
        group="Network", modes=ANIMA_LORA,
        help="LoRA rank. 8-16 is the documented starting point for Anima."),
    opt("network_alpha", flag="network_alpha", type="float", default=16,
        group="Network", modes=ANIMA_LORA,
        help="LoRA scaling; the effective scale is alpha/dim."),
    opt("network_dropout", flag="network_dropout", type="float", default=None,
        group="Network", modes=ANIMA_LORA,
        help="Drop whole LoRA neurons with this probability."),
    opt("network_weights", flag="network_weights", type="path", default=None,
        group="Network", modes=ANIMA_LORA,
        help="Continue training from this existing LoRA file."),
    opt("dim_from_weights", flag="dim_from_weights", type="bool", default=False,
        group="Network", modes=ANIMA_LORA, advanced=True,
        help="Take the rank from network_weights instead of network_dim."),
    opt("network_train_unet_only", flag="network_train_unet_only", type="bool", default=True,
        group="Network", modes=ANIMA_LORA,
        help="Train only the DiT. Required if you cache text-encoder outputs."),
    opt("scale_weight_norms", flag="scale_weight_norms", type="float", default=None,
        group="Network", modes=ANIMA_LORA, advanced=True,
        help="Clip each LoRA module's weight norm to this value."),
    opt("training_comment", flag="training_comment", type="str", default=None,
        group="Saving", modes=ANIMA_LORA, advanced=True,
        help="Free-text comment stored in the LoRA metadata."),
    # --- passed through --network_args ---
    opt("train_llm_adapter", flag="train_llm_adapter", type="bool", default=False,
        emit="network_args", group="Network", modes=ANIMA_LORA,
        help="Also attach LoRA to the LLM adapter."),
    opt("include_patterns", flag="include_patterns", type="str", default=None,
        emit="network_args", group="Network", modes=ANIMA_LORA, advanced=True,
        help="Python list of regexes; only matching modules get LoRA."),
    opt("exclude_patterns", flag="exclude_patterns", type="str", default=None,
        emit="network_args", group="Network", modes=ANIMA_LORA, advanced=True,
        help="Python list of regexes; matching modules are skipped."),
    opt("rank_dropout", flag="rank_dropout", type="float", default=None,
        emit="network_args", group="Network", modes=ANIMA_LORA, advanced=True,
        help="Drop individual ranks with this probability."),
    opt("module_dropout", flag="module_dropout", type="float", default=None,
        emit="network_args", group="Network", modes=ANIMA_LORA, advanced=True,
        help="Skip whole LoRA modules with this probability."),
]

# ---------------------------------------------------------------- Optimizer

OPTIMIZER_OPTIONS: list[Option] = [
    opt("unet_lr", flag="unet_lr", type="float", default=None,
        group="Optimizer", modes=ANIMA_LORA,
        help="Learning rate for the DiT; empty falls back to learning_rate."),
    opt("text_encoder_lr", flag="text_encoder_lr", type="float", default=None,
        group="Optimizer", modes=ANIMA_LORA,
        help="Learning rate for the text encoder; empty falls back to learning_rate."),
    opt("self_attn_lr", flag="self_attn_lr", type="float", default=None,
        group="Optimizer", modes=ANIMA_ALL, advanced=True,
        help="Override the learning rate for self-attention blocks."),
    opt("cross_attn_lr", flag="cross_attn_lr", type="float", default=None,
        group="Optimizer", modes=ANIMA_ALL, advanced=True,
        help="Override the learning rate for cross-attention blocks."),
    opt("mlp_lr", flag="mlp_lr", type="float", default=None,
        group="Optimizer", modes=ANIMA_ALL, advanced=True,
        help="Override the learning rate for MLP blocks."),
    opt("mod_lr", flag="mod_lr", type="float", default=None,
        group="Optimizer", modes=ANIMA_ALL, advanced=True,
        help="Override the learning rate for modulation layers."),
    opt("llm_adapter_lr", flag="llm_adapter_lr", type="float", default=None,
        group="Optimizer", modes=ANIMA_ALL, advanced=True,
        help="Override the learning rate for the LLM adapter."),
]

# ---------------------------------------------------------------- Loss & Noise

LOSS_OPTIONS: list[Option] = [
    opt("timestep_sampling", flag="timestep_sampling", type="choice", default="sigmoid",
        choices=TIMESTEP_SAMPLING, group="Loss & Noise", modes=ANIMA_ALL,
        help="How training timesteps are drawn. 'sigmoid' is the documented default."),
    opt("discrete_flow_shift", flag="discrete_flow_shift", type="float", default=None,
        group="Loss & Noise", modes=ANIMA_ALL,
        help="Shift applied to the flow schedule; used by the 'shift' sampling mode."),
    opt("sigmoid_scale", flag="sigmoid_scale", type="float", default=None,
        group="Loss & Noise", modes=ANIMA_ALL, advanced=True,
        help="Width of the sigmoid timestep distribution."),
    opt("weighting_scheme", flag="weighting_scheme", type="choice", default=None,
        choices=WEIGHTING_SCHEMES, group="Loss & Noise", modes=ANIMA_ALL, advanced=True,
        help="Per-timestep loss weighting scheme."),
    opt("logit_mean", flag="logit_mean", type="float", default=None,
        group="Loss & Noise", modes=ANIMA_ALL, advanced=True,
        help="Mean of the logit_normal weighting scheme; only used by that scheme."),
    opt("logit_std", flag="logit_std", type="float", default=None,
        group="Loss & Noise", modes=ANIMA_ALL, advanced=True,
        help="Standard deviation of the logit_normal weighting scheme."),
    opt("mode_scale", flag="mode_scale", type="float", default=None,
        group="Loss & Noise", modes=ANIMA_ALL, advanced=True,
        help="Scale of the mode weighting scheme; only used by that scheme."),
]

# ---------------------------------------------------------------- Memory & Speed

MEMORY_OPTIONS: list[Option] = [
    opt("attn_mode", flag="attn_mode", type="choice", default="sdpa", choices=ATTN_MODES,
        group="Memory & Speed", modes=ANIMA_ALL,
        help="Attention backend. 'sdpa'/'torch' need no extra packages."),
    opt("split_attn", flag="split_attn", type="bool", default=False,
        group="Memory & Speed", modes=ANIMA_ALL,
        help="Compute attention per sample. Required by the xformers backend."),
    opt("blocks_to_swap", flag="blocks_to_swap", type="int", default=None,
        group="Memory & Speed", modes=ANIMA_ALL,
        help=f"Offload this many DiT blocks to CPU (max {MAX_BLOCKS_TO_SWAP}). "
             "Big VRAM saving, slower steps."),
    opt("unsloth_offload_checkpointing", flag="unsloth_offload_checkpointing",
        type="bool", default=False, group="Memory & Speed", modes=ANIMA_ALL,
        help="Offload checkpointed activations to CPU (Unsloth style). "
             "Cannot be combined with blocks_to_swap."),
    opt("cpu_offload_checkpointing", flag="cpu_offload_checkpointing",
        type="bool", default=False, group="Memory & Speed", modes=ANIMA_ALL, advanced=True,
        help="Offload checkpointed activations to CPU. Cannot be combined with blocks_to_swap."),
    opt("vae_chunk_size", flag="vae_chunk_size", type="int", default=64,
        group="Memory & Speed", modes=ANIMA_ALL,
        help="Chunked VAE decoding; lower uses less VRAM."),
    opt("vae_disable_cache", flag="vae_disable_cache", type="bool", default=True,
        group="Memory & Speed", modes=ANIMA_ALL,
        help="Disable the VAE's internal feature cache to save VRAM."),
    opt("compile", flag="compile", type="bool", default=False,
        group="Memory & Speed", modes=ANIMA_LORA, advanced=True,
        help="Compile the DiT with torch.compile. Mutually exclusive with torch_compile."),
    opt("compile_mode", flag="compile_mode", type="choice", default=None,
        choices=COMPILE_MODES, group="Memory & Speed", modes=ANIMA_LORA, advanced=True,
        help="torch.compile mode; only used with compile."),
    opt("fp8_base", flag="fp8_base", type="bool", default=False,
        group="Memory & Speed", modes=ANIMA_ALL, advanced=True,
        help="Keep the frozen base model in fp8 to save VRAM."),
]

# ---------------------------------------------------------------- Samples

SAMPLE_OPTIONS: list[Option] = [
    opt("skip_latents_validity_check", flag="skip_latents_validity_check",
        type="bool", default=False, group="Memory & Speed", modes=ANIMA_FT, advanced=True,
        help="Skip validating a reused latent cache; faster startup, riskier."),
]


def options() -> list[Option]:
    return [
        *MODEL_OPTIONS,
        *NETWORK_OPTIONS,
        *OPTIMIZER_OPTIONS,
        *LOSS_OPTIONS,
        *MEMORY_OPTIONS,
        *SAMPLE_OPTIONS,
    ]


MODES = {
    "anima_lora": {
        "id": "anima_lora",
        "label": "Anima - LoRA",
        "family": "anima",
        "kind": "lora",
        "script": "anima_train_network.py",
        "network_module": NETWORK_MODULE,
        "defaults": {},
    },
    "anima_finetune": {
        "id": "anima_finetune",
        "label": "Anima - Fine-tune",
        "family": "anima",
        "kind": "finetune",
        "script": "anima_train.py",
        "network_module": None,
        "defaults": {},
    },
}
