"""Turn a mode + a values dict into a runnable sd-scripts command.

Emission strategy
-----------------
Training arguments go into ``config.toml`` and are passed with
``--config_file``. sd-scripts' ``read_config_from_file`` loads that TOML into
an ``argparse.Namespace`` and then calls ``parser.parse_args(namespace=...)``,
so anything also given on the command line still wins. Only three things are
therefore passed on the command line: ``--config_file``, ``--dataset_config``
and the user's verbatim ``extra_args``.

Dataset arguments go into ``dataset.toml`` (``--dataset_config``), because
``[[datasets.subsets]]`` has no command-line equivalent.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomli_w

from .dataset import Resolved, parse_resolution, resolve_all
from .paths import ROOT, clean_dir
from .schema import MODES, option_map
from .schema.anima import MAX_BLOCKS_TO_SWAP
from .schema.common import SECRET_KEYS

# sd-scripts' config_util lets most subset keys "ascend" to the [[datasets]]
# table, which is where LunarTrain puts them. These two are declared
# subset-distinct instead, so the builder copies them into every row.
_SUBSET_ONLY = frozenset({"alpha_mask"})

SD_SCRIPTS = ROOT / "sd-scripts"
VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"

_ADAFACTOR_NAMES = {"adafactor"}


# ---------------------------------------------------------------- helpers


def is_unset(value: Any) -> bool:
    """A value LunarTrain should not emit at all."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value is False
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return False


def _split_kv(value: Any) -> list[str]:
    """Normalise a ``kv`` option into a list of ``key=value`` tokens."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [f"{k}={v}" for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    return [t for t in shlex.split(str(value), posix=False) if t.strip()]


def _toml_bool(value: Any) -> str:
    return "true" if value else "false"


@dataclass
class BuildResult:
    command: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    run_dir: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "files": self.files,
            "warnings": self.warnings,
            "errors": self.errors,
            "config": self.config,
            "dataset": self.dataset,
            "run_dir": self.run_dir,
        }


# ---------------------------------------------------------------- validation


def _validate(mode: str, v: dict[str, Any], res: BuildResult,
              resolved: Resolved) -> None:
    if not is_unset(v.get("lr_warmup_steps")):
        try:
            _steps_or_ratio(v["lr_warmup_steps"])
        except ValueError:
            res.errors.append("Warm-up steps must be a number, such as 100 or 0.05.")

    info = MODES[mode]
    family, kind = info["family"], info["kind"]

    # --- required paths ---------------------------------------------------
    required = ["pretrained_model_name_or_path"]
    if family == "anima":
        required += ["qwen3", "vae"]
    for key in required:
        raw = v.get(key)
        if is_unset(raw):
            res.errors.append(f"{key} is required.")
        elif not Path(str(raw)).exists():
            res.errors.append(f"{key}: path does not exist: {raw}")

    for key in ("vae", "llm_adapter_path", "t5_tokenizer_path", "network_weights", "resume"):
        raw = v.get(key)
        if not is_unset(raw) and not Path(str(raw)).exists():
            res.errors.append(f"{key}: path does not exist: {raw}")

    # The dataset folder is resolved once, in app/dataset.py, and its errors
    # are reported verbatim so the form, the preview and the builder agree.
    res.errors.extend(resolved.errors)

    # --- exactly one of epochs / steps ------------------------------------
    has_ep = not is_unset(v.get("max_train_epochs"))
    has_st = not is_unset(v.get("max_train_steps"))
    if has_ep and has_st:
        res.errors.append(
            "Set either max_train_epochs or max_train_steps, not both."
        )
    elif not has_ep and not has_st:
        res.errors.append("Set one of max_train_epochs or max_train_steps.")

    # --- SDXL LoRA: cached TE outputs need unet-only training -------------
    if family == "sdxl" and kind == "lora" and v.get("cache_text_encoder_outputs"):
        if not v.get("network_train_unet_only"):
            v["network_train_unet_only"] = True
            res.warnings.append(
                "cache_text_encoder_outputs requires network_train_unet_only on "
                "SDXL LoRA; enabled it for you."
            )
        if v.get("network_train_text_encoder_only"):
            res.errors.append(
                "cache_text_encoder_outputs cannot be combined with "
                "network_train_text_encoder_only."
            )

    # --- fused_backward_pass ----------------------------------------------
    if v.get("fused_backward_pass"):
        opt_type = str(v.get("optimizer_type") or "")
        if opt_type.split(".")[-1].lower() not in _ADAFACTOR_NAMES:
            res.errors.append(
                "fused_backward_pass only works with optimizer_type = Adafactor "
                f"(got {opt_type or 'unset'})."
            )
        if int(v.get("gradient_accumulation_steps") or 1) != 1:
            res.errors.append(
                "fused_backward_pass requires gradient_accumulation_steps = 1."
            )

    # --- Anima memory flags -----------------------------------------------
    if family == "anima":
        swap = v.get("blocks_to_swap")
        if not is_unset(swap):
            swap = int(swap)
            if swap > MAX_BLOCKS_TO_SWAP:
                res.errors.append(
                    f"blocks_to_swap must be at most {MAX_BLOCKS_TO_SWAP} (got {swap})."
                )
            if swap > 0 and (
                v.get("unsloth_offload_checkpointing") or v.get("cpu_offload_checkpointing")
            ):
                res.errors.append(
                    "blocks_to_swap cannot be combined with "
                    "unsloth_offload_checkpointing or cpu_offload_checkpointing."
                )
        if v.get("unsloth_offload_checkpointing") and v.get("cpu_offload_checkpointing"):
            res.errors.append(
                "Pick either unsloth_offload_checkpointing or "
                "cpu_offload_checkpointing, not both."
            )
        if str(v.get("attn_mode") or "") == "xformers" and not v.get("split_attn"):
            v["split_attn"] = True
            res.warnings.append(
                "attn_mode = xformers requires split_attn on Anima; enabled it for you."
            )
        if v.get("compile") and v.get("torch_compile"):
            res.errors.append("compile and torch_compile are mutually exclusive.")

    # --- user-supplied output/log dirs are ignored -------------------------
    for key in ("output_dir", "logging_dir"):
        if not is_unset(v.get(key)):
            res.warnings.append(
                f"{key} is managed by LunarTrain and was replaced with the "
                "train folder."
            )

    # --- same-named checkpoints already in the train folder ---------------
    # A warning, never an error: overwriting last night's attempt is often
    # exactly what you meant.
    train_dir = clean_dir(v.get("train_dir"))
    name = clean_dir(v.get("output_name"))
    if name and (name in (".", "..") or any(c in name for c in '/\\:*?"<>|')):
        res.errors.append("output_name must be a file name, without path separators.")
    if train_dir and name:
        try:
            clashes = sorted(
                p.name for p in Path(train_dir).glob(name + "*.safetensors")
                if p.is_file()
            )
        except OSError:
            clashes = []
        if clashes:
            shown = ", ".join(clashes[:3])
            more = "" if len(clashes) <= 3 else f" and {len(clashes) - 3} more"
            res.warnings.append(
                f"{len(clashes)} file"
                + ("" if len(clashes) == 1 else "s")
                + f" named {name}... already sit in the train folder "
                f"({shown}{more}). This run writes over "
                + ("it" if len(clashes) == 1 else "the ones it reaches")
                + "."
            )


# ---------------------------------------------------------------- dataset


def _build_dataset(mode: str, v: dict[str, Any], resolved: Resolved) -> dict[str, Any]:
    omap = option_map(mode)

    general: dict[str, Any] = {}
    dataset_level: dict[str, Any] = {}
    per_subset: dict[str, Any] = {}
    for key, o in omap.items():
        if o.emit != "dataset":
            continue
        val = v.get(key, o.default)
        if is_unset(val):
            continue
        flag = o.flag or key
        if flag == "resolution":
            # sd-scripts' dataset config wants an int or [w, h], never "w,h"
            val = list(parse_resolution(val))
        elif o.type == "float":
            # the browser sends 0 for 0.0; the validator is strict about type
            val = float(val)
        elif o.type == "int":
            val = int(val)
        if o.section == "general":
            general[flag] = val
        elif key in _SUBSET_ONLY:
            per_subset[flag] = val
        else:
            dataset_level[flag] = val

    subsets_out: list[dict[str, Any]] = []
    for sub in resolved.subsets:
        row: dict[str, Any] = {
            "image_dir": sub.image_dir,
            "num_repeats": sub.num_repeats,
        }
        if sub.is_reg:
            row["is_reg"] = True
        row.update(per_subset)
        subsets_out.append(row)

    ds: dict[str, Any] = {}
    ds["general"] = general
    entry = dict(dataset_level)
    entry["subsets"] = subsets_out
    ds["datasets"] = [entry]
    return ds


# ---------------------------------------------------------------- config


def _steps_or_ratio(value: Any) -> int | float:
    """Whole steps from 1 up, a fraction of the run below that; "5%" is 0.05.

    sd-scripts converts this itself on the command line, but takes a value
    from config.toml as it stands and crashes on text.
    """
    text = str(value).strip()
    number = float(text[:-1]) / 100 if text.endswith("%") else float(text)
    if not 0 <= number < float("inf"):
        raise ValueError(text)
    return int(number) if number >= 1 else number


def _build_config(mode: str, v: dict[str, Any], run_dir: Path) -> tuple[dict[str, Any], list[str]]:
    info = MODES[mode]
    omap = option_map(mode)
    cfg: dict[str, Any] = {}
    net_args: list[str] = []
    opt_args: list[str] = []
    notes: list[str] = []

    for key, o in omap.items():
        if o.emit in ("dataset", "ui"):
            continue
        val = v.get(key, o.default)
        if is_unset(val):
            continue
        flag = o.flag or key
        if o.emit == "network_args":
            net_args.append(f"{flag}={_toml_bool(val) if isinstance(val, bool) else val}")
        elif o.emit == "optimizer_args":
            opt_args.extend(_split_kv(val))
        elif o.type == "kv":
            cfg[flag] = _split_kv(val)
        elif key == "lr_warmup_steps":
            try:
                cfg[flag] = _steps_or_ratio(val)
            except ValueError:
                pass  # reported by _validate
        else:
            cfg[flag] = val

    # SDXL attention backend: one UI choice -> one store_true flag.
    if info["family"] == "sdxl":
        attn = str(v.get("attention") or "sdpa")
        if attn in ("sdpa", "xformers", "mem_eff_attn"):
            cfg[attn] = True

    if info["network_module"]:
        cfg["network_module"] = info["network_module"]
    if net_args:
        cfg["network_args"] = net_args
    if opt_args:
        cfg["optimizer_args"] = opt_args

    # Flat, like kohya_ss: checkpoints and sd-scripts' own "sample" folder go
    # straight into the train folder, and only LunarTrain's bookkeeping lives
    # in the run folder. With no train folder set the form is already in
    # error, so the run folder stands in and nothing is written.
    train_dir = clean_dir(v.get("train_dir"))
    cfg["output_dir"] = str(Path(train_dir).expanduser().resolve()) if train_dir else str(run_dir)
    cfg["logging_dir"] = str(run_dir / "tensorboard")

    # log_with = "none" means "do not pass --log_with at all".
    if str(cfg.get("log_with", "none")) == "none":
        cfg.pop("log_with", None)
        cfg.pop("log_prefix", None)

    # Secrets never reach config.toml; runner.py passes them via the environment.
    for key in SECRET_KEYS:
        if cfg.pop(key, None) is not None:
            notes.append(f"{key} is passed via the environment, not written to disk.")

    return cfg, notes


# ---------------------------------------------------------------- entry point


def build(mode: str, values: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
    """Validate ``values`` for ``mode`` and write the run's config files.

    Returns a dict with ``command``, ``files``, ``warnings`` and ``errors``.
    When ``errors`` is non-empty nothing is written and ``command`` is empty.
    """
    if mode not in MODES:
        return BuildResult(errors=[f"unknown mode: {mode}"]).as_dict()

    info = MODES[mode]
    v = dict(values)
    # Mode-level defaults (e.g. v-pred flags) apply unless the caller set them.
    for key, default in info.get("defaults", {}).items():
        v.setdefault(key, default)

    run_dir = Path(run_dir).resolve()
    res = BuildResult(run_dir=str(run_dir))

    script = SD_SCRIPTS / info["script"]
    if not script.exists():
        res.errors.append(
            f"{info['script']} not found in sd-scripts. Run install.bat."
        )

    resolved = resolve_all(v)
    _validate(mode, v, res, resolved)

    cfg, notes = _build_config(mode, v, run_dir)
    res.warnings.extend(notes)
    res.config = cfg
    res.dataset = _build_dataset(mode, v, resolved)

    config_path = run_dir / "config.toml"
    dataset_path = run_dir / "dataset.toml"
    prompts_path = run_dir / "sample_prompts.txt"

    prompts = v.get("sample_prompts")
    wants_samples = not is_unset(prompts)
    if wants_samples:
        cfg["sample_prompts"] = str(prompts_path)
    else:
        cfg.pop("sample_prompts", None)
        for key in ("sample_every_n_steps", "sample_every_n_epochs", "sample_at_first"):
            if not is_unset(cfg.get(key)):
                cfg.pop(key, None)
                res.warnings.append(
                    f"{key} was dropped because no sample prompts were given."
                )

    extra = [t for t in shlex.split(str(v.get("extra_args") or ""), posix=False)]

    res.command = [
        str(VENV_PYTHON),
        "-m",
        "accelerate.commands.launch",
        "--num_cpu_threads_per_process",
        "1",
        str(ROOT / "app" / "sd_launch.py"),
        str(script),
        "--config_file",
        str(config_path),
        "--dataset_config",
        str(dataset_path),
        *extra,
    ]

    if res.errors:
        res.command = []
        return res.as_dict()

    run_dir.mkdir(parents=True, exist_ok=True)
    # The only folder the run needs up front: TensorBoard will not start on a
    # log directory that does not exist yet.
    (run_dir / "tensorboard").mkdir(exist_ok=True)

    config_path.write_text(tomli_w.dumps(cfg), encoding="utf-8")
    dataset_path.write_text(tomli_w.dumps(res.dataset), encoding="utf-8")
    res.files = {
        "config.toml": str(config_path),
        "dataset.toml": str(dataset_path),
    }
    if wants_samples:
        prompts_path.write_text(str(prompts).strip() + "\n", encoding="utf-8")
        res.files["sample_prompts.txt"] = str(prompts_path)

    return res.as_dict()
