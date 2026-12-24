"""Declarative option registry: shared pieces.

An ``Option`` describes one knob the UI can show and (usually) one argument
LunarTrain passes to an sd-scripts training script.

Fields
------
key       stable identifier used in the values dict / presets / run.json
flag      the sd-scripts argument name, or ``None`` for UI-only options
type      one of TYPES
default   value meaning "unset" for optional knobs, or the shipped default
choices   list of allowed values for ``choice`` type
modes     which of the six modes this option applies to
group     UI group (see GROUPS)
advanced  hidden behind the "advanced" toggle in the UI
help      one terse line
emit      where the value ends up: see EMIT
section   for ``emit="dataset"``: which TOML table it belongs to

Adding a new model family means adding a new schema module plus a MODES entry;
nothing here needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

# ---------------------------------------------------------------- vocabulary

TYPES = ("bool", "int", "float", "str", "path", "choice", "list", "kv", "text")

GROUPS = (
    "Model",
    "Dataset",
    "Network",
    "Optimizer",
    "Schedule",
    "Loss & Noise",
    "Memory & Speed",
    "Saving",
    "Samples",
    "Validation",
    "Logging",
    "Advanced",
)

# cli            -> top-level key in config.toml (or a CLI arg)
# network_args   -> appended to --network_args as key=value
# optimizer_args -> appended to --optimizer_args as key=value
# dataset        -> written into dataset.toml
# ui             -> never reaches sd-scripts (LunarTrain bookkeeping only)
EMIT = ("cli", "network_args", "optimizer_args", "dataset", "ui")

DATASET_SECTIONS = ("general", "datasets", "subsets")

# ---------------------------------------------------------------- mode sets

SDXL_LORA = ("sdxl_lora", "sdxl_vpred_lora")
SDXL_FT = ("sdxl_finetune", "sdxl_vpred_finetune")
SDXL_ALL = SDXL_LORA + SDXL_FT
ANIMA_LORA = ("anima_lora",)
ANIMA_FT = ("anima_finetune",)
ANIMA_ALL = ANIMA_LORA + ANIMA_FT
LORA_ALL = SDXL_LORA + ANIMA_LORA
FT_ALL = SDXL_FT + ANIMA_FT
ALL_MODES = SDXL_ALL + ANIMA_ALL
VPRED_MODES = ("sdxl_vpred_lora", "sdxl_vpred_finetune")


@dataclass(frozen=True)
class Option:
    key: str
    type: str
    group: str
    help: str
    modes: tuple[str, ...]
    flag: str | None = None
    default: Any = None
    choices: tuple[Any, ...] | None = None
    advanced: bool = False
    emit: str = "cli"
    section: str | None = None
    free_text: bool = False  # a `choice` that also accepts arbitrary text

    def __post_init__(self) -> None:  # pragma: no cover - sanity only
        assert self.type in TYPES, f"{self.key}: bad type {self.type}"
        assert self.group in GROUPS, f"{self.key}: bad group {self.group}"
        assert self.emit in EMIT, f"{self.key}: bad emit {self.emit}"
        if self.section is not None:
            assert self.section in DATASET_SECTIONS, f"{self.key}: bad section"

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "flag": self.flag,
            "type": self.type,
            "default": self.default,
            "choices": list(self.choices) if self.choices else None,
            "group": self.group,
            "advanced": self.advanced,
            "help": self.help,
            "emit": self.emit,
            "section": self.section,
            "free_text": self.free_text,
        }


def opt(key: str, **kw: Any) -> Option:
    return Option(key=key, **kw)


def rescope(options: Sequence[Option], key: str, modes: tuple[str, ...]) -> list[Option]:
    """Return a copy of ``options`` with ``key`` limited to ``modes``.

    Used by the --help verification pass to narrow an option that turned out
    not to exist in every mode it was declared for.
    """
    out: list[Option] = []
    for o in options:
        if o.key != key:
            out.append(o)
        elif modes:
            out.append(Option(**{**o.__dict__, "modes": modes}))
    return out


# ---------------------------------------------------------------- choices

OPTIMIZERS = (
    "AdamW",
    "AdamW8bit",
    "PagedAdamW8bit",
    "Lion",
    "Lion8bit",
    "SGDNesterov",
    "DAdaptAdam",
    "Prodigy",
    "Adafactor",
    "RAdamScheduleFree",
    "AdamWScheduleFree",
    "SGDScheduleFree",
)

LR_SCHEDULERS = (
    "constant",
    "constant_with_warmup",
    "linear",
    "cosine",
    "cosine_with_restarts",
    "cosine_with_min_lr",
    "polynomial",
    "inverse_sqrt",
    "warmup_stable_decay",
    "piecewise_constant",
    "adafactor",
)

PRECISIONS = ("no", "fp16", "bf16")
SAVE_PRECISIONS = ("float", "fp16", "bf16")
LOSS_TYPES = ("l2", "huber", "smooth_l1")
HUBER_SCHEDULES = ("constant", "exponential", "snr")
LOG_WITH = ("none", "tensorboard", "wandb", "all")

# ---------------------------------------------------------------- Dataset
# Everything here is written to dataset.toml, never to config.toml.

DATASET_OPTIONS: list[Option] = [
    opt("resolution", flag="resolution", type="str", default="1024,1024",
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        help="Training resolution as W,H (or a single number for a square)."),
    opt("batch_size", flag="batch_size", type="int", default=1,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        help="Images per step per device."),
    opt("enable_bucket", flag="enable_bucket", type="bool", default=True,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        help="Group images into aspect-ratio buckets instead of cropping to one shape."),
    opt("min_bucket_reso", flag="min_bucket_reso", type="int", default=512,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        help="Smallest bucket edge."),
    opt("max_bucket_reso", flag="max_bucket_reso", type="int", default=2048,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        help="Largest bucket edge."),
    opt("bucket_reso_steps", flag="bucket_reso_steps", type="int", default=64,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        advanced=True, help="Bucket sizes are rounded to this multiple."),
    opt("bucket_no_upscale", flag="bucket_no_upscale", type="bool", default=False,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        advanced=True, help="Never enlarge images to fill a bucket."),
    opt("caption_extension", flag="caption_extension", type="str", default=".txt",
        group="Dataset", modes=ALL_MODES, emit="dataset", section="general",
        help="Extension of the caption file next to each image."),
]

# The dataset is one train folder. app/dataset.py turns it into the
# [[datasets.subsets]] rows sd-scripts wants, so these three are UI-only:
# the builder consumes them itself and never passes them as arguments.
FOLDER_OPTIONS: list[Option] = [
    opt("train_dir", flag=None, type="path", default="", emit="ui",
        group="Dataset", modes=ALL_MODES,
        help="The folder your dataset folders sit in. Every subfolder named "
             "like 3_mychar trains three times per epoch; anything else in "
             "here is ignored. Checkpoints, samples and the run folder are "
             "written here too."),
    opt("num_repeats", flag=None, type="int", default=None, emit="ui",
        group="Dataset", modes=ALL_MODES,
        help="Leave this empty and every folder uses the number in its own "
             "name. Put a number here to override all of them for this run."),
    opt("reg_dataset_dir", flag=None, type="path", default=None, emit="ui",
        group="Dataset", modes=ALL_MODES, advanced=True,
        help="Optional folder of regularisation images. This one is a plain "
             "dataset folder: images in it, or subfolders of images."),
]

# Options sd-scripts reads per subset. LunarTrain exposes them once and
# applies them to every resolved subset: the ascendable ones go in the
# [[datasets]] table, the rest are copied into each subset row by the
# builder (see builder._SUBSET_ONLY).
PER_SUBSET_OPTIONS: list[Option] = [
    opt("class_tokens", flag="class_tokens", type="str", default=None,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        help="Caption used for images that have no caption file."),
    opt("keep_tokens", flag="keep_tokens", type="int", default=0,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        help="Leading comma-separated tokens that shuffling never moves."),
    opt("keep_tokens_separator", flag="keep_tokens_separator", type="str", default=None,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        advanced=True, help="String marking the end of the kept-token block."),
    opt("shuffle_caption", flag="shuffle_caption", type="bool", default=False,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        help="Shuffle comma-separated caption tokens each time an image is used."),
    opt("caption_prefix", flag="caption_prefix", type="str", default=None,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        advanced=True, help="Text prepended to every caption."),
    opt("caption_suffix", flag="caption_suffix", type="str", default=None,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        advanced=True, help="Text appended to every caption."),
    opt("caption_dropout_rate", flag="caption_dropout_rate", type="float", default=0.0,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        advanced=True, help="Chance of dropping the whole caption."),
    opt("caption_tag_dropout_rate", flag="caption_tag_dropout_rate", type="float", default=0.0,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        advanced=True, help="Chance of dropping each individual tag."),
    opt("flip_aug", flag="flip_aug", type="bool", default=False,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        help="Randomly mirror images horizontally."),
    opt("random_crop", flag="random_crop", type="bool", default=False,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        advanced=True, help="Crop at a random offset instead of centre."),
    opt("alpha_mask", flag="alpha_mask", type="bool", default=False,
        group="Dataset", modes=ALL_MODES, emit="dataset", section="datasets",
        advanced=True, help="Use the image alpha channel as a loss mask."),
]

# Old presets and run snapshots carried a values["subsets"] list. These keys
# moved to the top level unchanged; presets.py migrates them on load.
LEGACY_SUBSET_KEYS: tuple[str, ...] = (
    "num_repeats", "caption_extension",
    "class_tokens", "keep_tokens", "keep_tokens_separator",
    "shuffle_caption", "caption_prefix", "caption_suffix",
    "caption_dropout_rate", "caption_tag_dropout_rate", "flip_aug",
    "random_crop", "alpha_mask",
)

# Dataset-level (not subset-level) per sd-scripts config_util
# DATASET_ASCENDABLE_SCHEMA.
DATASET_OPTIONS.append(
    opt("validation_split", flag="validation_split", type="float", default=0.0,
        group="Validation", modes=LORA_ALL, emit="dataset", section="general",
        help="Fraction of the dataset held back for validation (LoRA modes only).")
)

# ---------------------------------------------------------------- Optimizer

OPTIMIZER_OPTIONS: list[Option] = [
    opt("learning_rate", flag="learning_rate", type="float", default=1e-4,
        group="Optimizer", modes=ALL_MODES,
        help="Base learning rate."),
    opt("optimizer_type", flag="optimizer_type", type="choice", default="AdamW8bit",
        choices=OPTIMIZERS, free_text=True, group="Optimizer", modes=ALL_MODES,
        help="Optimizer class; any importable path also works (e.g. pytorch_optimizer.CAME)."),
    opt("optimizer_args", flag="optimizer_args", type="kv", default=None,
        group="Optimizer", modes=ALL_MODES, emit="optimizer_args", advanced=True,
        help="Extra key=value arguments passed to the optimizer."),
    opt("max_grad_norm", flag="max_grad_norm", type="float", default=1.0,
        group="Optimizer", modes=ALL_MODES, advanced=True,
        help="Gradient clipping norm; 0 disables clipping."),
]

# ---------------------------------------------------------------- Schedule

SCHEDULE_OPTIONS: list[Option] = [
    # Defaulted so a fresh form only reports what the user must actually
    # supply. max_train_steps stays unset: exactly one of the two may be set.
    opt("max_train_epochs", flag="max_train_epochs", type="int", default=10,
        group="Schedule", modes=ALL_MODES,
        help="Stop after this many epochs. Set this or max_train_steps, not both."),
    opt("max_train_steps", flag="max_train_steps", type="int", default=None,
        group="Schedule", modes=ALL_MODES,
        help="Stop after this many steps. Set this or max_train_epochs, not both."),
    opt("lr_scheduler", flag="lr_scheduler", type="choice", default="constant",
        choices=LR_SCHEDULERS, group="Schedule", modes=ALL_MODES,
        help="Learning-rate schedule shape."),
    opt("lr_warmup_steps", flag="lr_warmup_steps", type="str", default=None,
        group="Schedule", modes=ALL_MODES,
        help="Warm-up steps; a value below 1 is read as a fraction of total steps."),
    opt("lr_scheduler_num_cycles", flag="lr_scheduler_num_cycles", type="int", default=1,
        group="Schedule", modes=ALL_MODES, advanced=True,
        help="Restarts for cosine_with_restarts."),
    opt("lr_scheduler_power", flag="lr_scheduler_power", type="float", default=1.0,
        group="Schedule", modes=ALL_MODES, advanced=True,
        help="Exponent for the polynomial schedule."),
    opt("lr_scheduler_min_lr_ratio", flag="lr_scheduler_min_lr_ratio", type="float", default=None,
        group="Schedule", modes=ALL_MODES, advanced=True,
        help="Floor for cosine_with_min_lr / warmup_stable_decay, as a ratio of the base LR."),
    opt("lr_scheduler_type", flag="lr_scheduler_type", type="str", default=None,
        group="Schedule", modes=ALL_MODES, advanced=True,
        help="Importable path to a custom scheduler class."),
    opt("lr_scheduler_args", flag="lr_scheduler_args", type="kv", default=None,
        group="Schedule", modes=ALL_MODES, advanced=True,
        help="Extra key=value arguments for a custom scheduler."),
    opt("gradient_accumulation_steps", flag="gradient_accumulation_steps", type="int", default=1,
        group="Schedule", modes=ALL_MODES,
        help="Accumulate this many micro-batches before each optimizer step."),
    opt("seed", flag="seed", type="int", default=None,
        group="Schedule", modes=ALL_MODES,
        help="Random seed; leave empty for a random one."),
]

# ---------------------------------------------------------------- Loss & Noise

LOSS_OPTIONS: list[Option] = [
    opt("loss_type", flag="loss_type", type="choice", default="l2", choices=LOSS_TYPES,
        group="Loss & Noise", modes=ALL_MODES,
        help="Loss function."),
    opt("huber_c", flag="huber_c", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Huber loss transition constant."),
    opt("huber_schedule", flag="huber_schedule", type="choice", default=None,
        choices=HUBER_SCHEDULES, group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="How huber_c varies with the timestep."),
    opt("huber_scale", flag="huber_scale", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Scale factor applied to the Huber loss."),
    opt("min_snr_gamma", flag="min_snr_gamma", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES,
        help="Min-SNR loss weighting; 5 is the usual value, empty disables it."),
    opt("debiased_estimation_loss", flag="debiased_estimation_loss", type="bool", default=False,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Debiased estimation loss weighting."),
    opt("v_pred_like_loss", flag="v_pred_like_loss", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Add a v-prediction-like loss term with this weight."),
    opt("scale_v_pred_loss_like_noise_pred", flag="scale_v_pred_loss_like_noise_pred",
        type="bool", default=False, group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Rescale v-pred loss to match eps-pred magnitudes."),
    opt("noise_offset", flag="noise_offset", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES,
        help="Constant offset added to the sampled noise."),
    opt("adaptive_noise_scale", flag="adaptive_noise_scale", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Scale noise_offset by the latent mean."),
    opt("multires_noise_iterations", flag="multires_noise_iterations", type="int", default=None,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Pyramid-noise iterations; 6-10 is typical."),
    opt("multires_noise_discount", flag="multires_noise_discount", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Per-level discount for pyramid noise."),
    opt("ip_noise_gamma", flag="ip_noise_gamma", type="float", default=None,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Input-perturbation noise strength."),
    opt("ip_noise_gamma_random_strength", flag="ip_noise_gamma_random_strength",
        type="bool", default=False, group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Randomise the input-perturbation strength each step."),
    opt("masked_loss", flag="masked_loss", type="bool", default=False,
        group="Loss & Noise", modes=ALL_MODES, advanced=True,
        help="Use conditioning-image masks to weight the loss."),
    # Only the train_network scripts take this; sdxl_train.py and
    # anima_train.py do not (checked against --help).
    opt("prior_loss_weight", flag="prior_loss_weight", type="float", default=None,
        group="Loss & Noise", modes=LORA_ALL, advanced=True,
        help="Weight of the loss on regularisation images. 1 treats them like "
             "training images; empty leaves the script default."),
]

# ---------------------------------------------------------------- Memory & Speed

MEMORY_OPTIONS: list[Option] = [
    opt("mixed_precision", flag="mixed_precision", type="choice", default="bf16",
        choices=PRECISIONS, group="Memory & Speed", modes=ALL_MODES,
        help="Autocast precision for training."),
    opt("save_precision", flag="save_precision", type="choice", default="bf16",
        choices=SAVE_PRECISIONS, group="Saving", modes=ALL_MODES,
        help="Precision of saved weights."),
    opt("full_bf16", flag="full_bf16", type="bool", default=False,
        group="Memory & Speed", modes=ALL_MODES,
        help="Keep gradients in bf16 too; saves memory, slightly less stable."),
    opt("full_fp16", flag="full_fp16", type="bool", default=False,
        group="Memory & Speed", modes=ALL_MODES, advanced=True,
        help="Keep gradients in fp16 too; needs mixed_precision=fp16."),
    opt("gradient_checkpointing", flag="gradient_checkpointing", type="bool", default=True,
        group="Memory & Speed", modes=ALL_MODES,
        help="Recompute activations instead of storing them; big VRAM saving."),
    opt("cache_latents", flag="cache_latents", type="bool", default=True,
        group="Memory & Speed", modes=ALL_MODES,
        help="Encode images to latents once up front. Disables flip/random crop."),
    opt("cache_latents_to_disk", flag="cache_latents_to_disk", type="bool", default=True,
        group="Memory & Speed", modes=ALL_MODES,
        help="Keep the latent cache on disk so it survives between runs."),
    opt("cache_text_encoder_outputs", flag="cache_text_encoder_outputs", type="bool", default=False,
        group="Memory & Speed", modes=ALL_MODES,
        help="Encode captions once up front. Rules out caption shuffling/dropout."),
    opt("cache_text_encoder_outputs_to_disk", flag="cache_text_encoder_outputs_to_disk",
        type="bool", default=False, group="Memory & Speed", modes=ALL_MODES,
        help="Keep the text-encoder cache on disk."),
    opt("max_data_loader_n_workers", flag="max_data_loader_n_workers", type="int", default=2,
        group="Memory & Speed", modes=ALL_MODES,
        help="Data loader worker processes."),
    opt("persistent_data_loader_workers", flag="persistent_data_loader_workers",
        type="bool", default=True, group="Memory & Speed", modes=ALL_MODES,
        help="Keep workers alive between epochs; faster, uses more RAM."),
]

# ---------------------------------------------------------------- Saving

SAVING_OPTIONS: list[Option] = [
    opt("output_name", flag="output_name", type="str", default="lunartrain",
        group="Saving", modes=ALL_MODES,
        help="Base filename for saved checkpoints."),
    opt("save_model_as", flag="save_model_as", type="choice", default="safetensors",
        choices=("safetensors", "ckpt"), group="Saving", modes=ALL_MODES,
        help="Checkpoint container format."),
    opt("save_every_n_epochs", flag="save_every_n_epochs", type="int", default=1,
        group="Saving", modes=ALL_MODES,
        help="Save a checkpoint every N epochs."),
    opt("save_every_n_steps", flag="save_every_n_steps", type="int", default=None,
        group="Saving", modes=ALL_MODES,
        help="Save a checkpoint every N steps."),
    opt("save_last_n_epochs", flag="save_last_n_epochs", type="int", default=None,
        group="Saving", modes=ALL_MODES, advanced=True,
        help="Keep only the newest N epoch checkpoints."),
    opt("save_state", flag="save_state", type="bool", default=False,
        group="Saving", modes=ALL_MODES, advanced=True,
        help="Also save optimizer state so training can be resumed."),
    opt("save_state_on_train_end", flag="save_state_on_train_end", type="bool", default=False,
        group="Saving", modes=ALL_MODES, advanced=True,
        help="Save resumable state once, at the end."),
    opt("resume", flag="resume", type="path", default=None,
        group="Saving", modes=ALL_MODES, advanced=True,
        help="Path to a saved state folder to resume from."),
    opt("metadata_title", flag="metadata_title", type="str", default=None,
        group="Saving", modes=ALL_MODES, advanced=True,
        help="Title recorded in the checkpoint metadata."),
    opt("metadata_author", flag="metadata_author", type="str", default=None,
        group="Saving", modes=ALL_MODES, advanced=True,
        help="Author recorded in the checkpoint metadata."),
]

# ---------------------------------------------------------------- Samples

SAMPLE_OPTIONS: list[Option] = [
    opt("sample_prompts", flag="sample_prompts", type="text", default=None,
        group="Samples", modes=ALL_MODES,
        help="Prompts for preview images, one per line; saved to sample_prompts.txt."),
    opt("sample_every_n_steps", flag="sample_every_n_steps", type="int", default=None,
        group="Samples", modes=ALL_MODES,
        help="Generate preview images every N steps."),
    opt("sample_every_n_epochs", flag="sample_every_n_epochs", type="int", default=None,
        group="Samples", modes=ALL_MODES,
        help="Generate preview images every N epochs."),
    opt("sample_at_first", flag="sample_at_first", type="bool", default=False,
        group="Samples", modes=ALL_MODES, advanced=True,
        help="Also generate previews before the first step."),
]

# ---------------------------------------------------------------- Validation
# Only the train_network-based scripts have these; the fine-tune scripts
# (sdxl_train.py / anima_train.py) do not. Verified against --help.

VALIDATION_OPTIONS: list[Option] = [
    opt("validation_seed", flag="validation_seed", type="int", default=None,
        group="Validation", modes=LORA_ALL,
        help="Seed used for validation batches."),
    opt("validate_every_n_steps", flag="validate_every_n_steps", type="int", default=None,
        group="Validation", modes=LORA_ALL,
        help="Run validation every N steps."),
    opt("validate_every_n_epochs", flag="validate_every_n_epochs", type="int", default=None,
        group="Validation", modes=LORA_ALL,
        help="Run validation every N epochs."),
    opt("max_validation_steps", flag="max_validation_steps", type="int", default=None,
        group="Validation", modes=LORA_ALL,
        help="Cap the number of validation batches."),
]

# ---------------------------------------------------------------- Logging

LOGGING_OPTIONS: list[Option] = [
    opt("log_with", flag="log_with", type="choice", default="none", choices=LOG_WITH,
        group="Logging", modes=ALL_MODES,
        help="Metrics backend. 'none' writes no tracker logs."),
    opt("log_prefix", flag="log_prefix", type="str", default=None,
        group="Logging", modes=ALL_MODES, advanced=True,
        help="Prefix for the log subdirectory name."),
    # Never persisted: presets.py and runs.py strip this, server.py passes it via env.
    opt("wandb_api_key", flag="wandb_api_key", type="str", default=None,
        group="Logging", modes=ALL_MODES, advanced=True,
        help="W&B API key. Never saved to presets or run snapshots."),
]

SECRET_KEYS = frozenset({"wandb_api_key"})

# ---------------------------------------------------------------- Advanced

ADVANCED_OPTIONS: list[Option] = [
    opt("extra_args", flag=None, type="text", default=None, emit="ui",
        group="Advanced", modes=ALL_MODES, advanced=True,
        help="Extra command-line arguments, appended verbatim."),
]

# UI-only options that the builder consumes itself.
RUN_OPTIONS: list[Option] = [
    opt("run_name", flag=None, type="str", default=None, emit="ui",
        group="Saving", modes=ALL_MODES,
        help="Name of the run folder under runs\\. Defaults to output_name + timestamp."),
]


def common_options() -> list[Option]:
    """Options shared by every model family."""
    return [
        *DATASET_OPTIONS,
        *FOLDER_OPTIONS,
        *PER_SUBSET_OPTIONS,
        *OPTIMIZER_OPTIONS,
        *SCHEDULE_OPTIONS,
        *LOSS_OPTIONS,
        *MEMORY_OPTIONS,
        *SAVING_OPTIONS,
        *SAMPLE_OPTIONS,
        *VALIDATION_OPTIONS,
        *LOGGING_OPTIONS,
        *RUN_OPTIONS,
        *ADVANCED_OPTIONS,
    ]
