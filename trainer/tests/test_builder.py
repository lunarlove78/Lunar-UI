from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import pytest

from app.builder import build
from app.presets import list_presets, load_preset
from app.schema import MODES

from conftest import values_for

EXPECTED_SCRIPT = {
    "sdxl_lora": "sdxl_train_network.py",
    "sdxl_finetune": "sdxl_train.py",
    "sdxl_vpred_lora": "sdxl_train_network.py",
    "sdxl_vpred_finetune": "sdxl_train.py",
    "anima_lora": "anima_train_network.py",
    "anima_finetune": "anima_train.py",
}

EXPECTED_NETWORK_MODULE = {
    "sdxl_lora": "networks.lora",
    "sdxl_vpred_lora": "networks.lora",
    "anima_lora": "networks.lora_anima",
}


def _read(path: str) -> dict:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


NEW_PRESETS = {
    "sdxl_vpred_lora": "sdxl_vpred_lora-0-prodigy-128-72",
    "anima_lora": "anima_lora-0-prodigy-128-96",
}


def base_preset(mode: str, vram: int = 24) -> dict:
    return load_preset(f"{mode}-{vram}gb", builtin=True)


# ---------------------------------------------------------------- shipped presets


def test_base_presets_exist():
    builtin = [p for p in list_presets() if p["builtin"]]
    assert len(builtin) == 26
    by_mode: dict[str, int] = {}
    for p in builtin:
        assert not p["warnings"], (p["file"], p["warnings"])
        by_mode[p["mode"]] = by_mode.get(p["mode"], 0) + 1
    expected = {m: 4 for m in MODES}
    # The two translated kohya_ss presets are extra for their mode.
    expected["sdxl_vpred_lora"] = 5
    expected["anima_lora"] = 5
    assert by_mode == expected


def test_the_translated_presets_are_listed_first_for_their_mode():
    for mode, stem in NEW_PRESETS.items():
        files = [p["file"] for p in list_presets(mode) if p["builtin"]]
        assert files[0] == stem + ".toml", files


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("vram", [24, 32])
def test_base_preset_builds(mode, vram, tmp_path, fake_model_paths):
    preset = base_preset(mode, vram)
    values = values_for(mode, preset["values"], fake_model_paths)
    res = build(mode, values, tmp_path / "run")

    assert res["errors"] == [], res["errors"]
    assert Path(res["command"][5]).name == "sd_launch.py"
    assert Path(res["command"][6]).name == EXPECTED_SCRIPT[mode]
    assert res["command"][1:5] == [
        "-m", "accelerate.commands.launch", "--num_cpu_threads_per_process", "1",
    ]
    assert res["command"][7] == "--config_file"
    assert res["command"][9] == "--dataset_config"

    cfg = _read(res["files"]["config.toml"])
    ds = _read(res["files"]["dataset.toml"])

    # output locations are forced into the run folder
    run = (tmp_path / "run").resolve()
    assert Path(cfg["output_dir"]) == Path(values["train_dir"])
    assert Path(cfg["logging_dir"]) == run / "tensorboard"

    # dataset lives in dataset.toml, never in config.toml
    assert "resolution" not in cfg
    assert ds["general"]["resolution"] == [1024, 1024]
    subs = ds["datasets"][0]["subsets"]
    assert len(subs) == 1
    assert subs[0]["image_dir"] == fake_model_paths["images"]
    assert subs[0]["num_repeats"] == 1

    # network module only for the LoRA modes
    if MODES[mode]["kind"] == "lora":
        assert cfg["network_module"] == EXPECTED_NETWORK_MODULE[mode]
        assert cfg["network_dim"] == preset["values"]["network_dim"]
    else:
        assert "network_module" not in cfg
        assert "network_dim" not in cfg

    # v-pred modes default the two v-pred flags on
    if "vpred" in mode:
        assert cfg["v_parameterization"] is True
        assert cfg["zero_terminal_snr"] is True
    else:
        assert "v_parameterization" not in cfg

    # family-specific flags land in the right family only
    if MODES[mode]["family"] == "anima":
        assert cfg["timestep_sampling"] == "sigmoid"
        assert cfg["attn_mode"] == "sdpa"
        assert cfg["vae_chunk_size"] == 64
        assert "sdpa" not in cfg          # SDXL-style attention flag
        assert "no_half_vae" not in cfg
    else:
        assert cfg["sdpa"] is True        # from the UI-only `attention` choice
        assert "attn_mode" not in cfg
        assert cfg["no_half_vae"] is True

    # secrets are never written
    assert "wandb_api_key" not in cfg


def test_vpred_mode_defaults_applied_without_preset(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_vpred_lora",
        {"max_train_epochs": 1},
        fake_model_paths,
    )
    res = build("sdxl_vpred_lora", values, tmp_path / "r")
    cfg = _read(res["files"]["config.toml"])
    assert cfg["v_parameterization"] is True
    assert cfg["zero_terminal_snr"] is True


def test_network_args_and_optimizer_args(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_lora",
        {
            "max_train_epochs": 1,
            "conv_dim": 8,
            "conv_alpha": 4,
            "optimizer_args": "weight_decay=0.01 betas=0.9,0.99",
        },
        fake_model_paths,
    )
    res = build("sdxl_lora", values, tmp_path / "r")
    assert res["errors"] == []
    cfg = _read(res["files"]["config.toml"])
    assert sorted(cfg["network_args"]) == ["conv_alpha=4", "conv_dim=8"]
    assert sorted(cfg["optimizer_args"]) == ["betas=0.9,0.99", "weight_decay=0.01"]
    # network_args keys must not also appear as top-level flags
    assert "conv_dim" not in cfg


def test_anima_bool_network_arg_is_lowercase_string(tmp_path, fake_model_paths):
    values = values_for(
        "anima_lora",
        {"max_train_epochs": 1, "train_llm_adapter": True},
        fake_model_paths,
    )
    res = build("anima_lora", values, tmp_path / "r")
    assert res["errors"] == []
    cfg = _read(res["files"]["config.toml"])
    assert "train_llm_adapter=true" in cfg["network_args"]


def test_extra_args_appended_verbatim(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_lora",
        {"max_train_epochs": 1, "extra_args": "--some_future_flag 7"},
        fake_model_paths,
    )
    res = build("sdxl_lora", values, tmp_path / "r")
    assert res["command"][-2:] == ["--some_future_flag", "7"]


def test_sample_prompts_written_and_flag_points_at_it(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_lora",
        {
            "max_train_epochs": 1,
            "sample_prompts": "a cat --w 1024 --h 1024",
            "sample_every_n_epochs": 1,
        },
        fake_model_paths,
    )
    res = build("sdxl_lora", values, tmp_path / "r")
    cfg = _read(res["files"]["config.toml"])
    assert Path(cfg["sample_prompts"]).is_file()
    assert "a cat" in Path(cfg["sample_prompts"]).read_text(encoding="utf-8")


def test_sample_schedule_dropped_without_prompts(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_lora",
        {"max_train_epochs": 1, "sample_every_n_epochs": 1},
        fake_model_paths,
    )
    res = build("sdxl_lora", values, tmp_path / "r")
    cfg = _read(res["files"]["config.toml"])
    assert "sample_every_n_epochs" not in cfg
    assert any("sample_every_n_epochs" in w for w in res["warnings"])


# ---------------------------------------------------------------- validation rules


def test_unknown_mode():
    res = build("nope", {}, "x")
    assert res["errors"] == ["unknown mode: nope"]


def test_missing_model_path_is_an_error(tmp_path, fake_model_paths):
    values = values_for("sdxl_lora", {"max_train_epochs": 1}, fake_model_paths)
    values["pretrained_model_name_or_path"] = str(tmp_path / "nope.safetensors")
    res = build("sdxl_lora", values, tmp_path / "r")
    assert any("does not exist" in e for e in res["errors"])
    assert res["command"] == []
    assert not (tmp_path / "r" / "config.toml").exists()


def test_missing_train_dir_is_an_error(tmp_path, fake_model_paths):
    values = values_for("sdxl_lora", {"max_train_epochs": 1}, fake_model_paths)
    values["train_dir"] = str(tmp_path / "nope")
    res = build("sdxl_lora", values, tmp_path / "r")
    assert any("train_dir is not a folder" in e for e in res["errors"])


def test_no_train_dir_is_an_error(tmp_path, fake_model_paths):
    values = values_for("sdxl_lora", {"max_train_epochs": 1}, fake_model_paths)
    values["train_dir"] = ""
    res = build("sdxl_lora", values, tmp_path / "r")
    assert any("train_dir is required" in e for e in res["errors"])


def test_folder_with_no_images_is_an_error(tmp_path, fake_model_paths):
    empty = tmp_path / "empty"
    empty.mkdir()
    values = values_for("sdxl_lora", {"max_train_epochs": 1}, fake_model_paths)
    values["train_dir"] = str(empty)
    res = build("sdxl_lora", values, tmp_path / "r")
    assert any("no dataset folders found" in e for e in res["errors"])


@pytest.mark.parametrize(
    "sched,expect",
    [
        ({}, "Set one of"),
        ({"max_train_epochs": 5, "max_train_steps": 500}, "not both"),
    ],
)
def test_exactly_one_of_epochs_or_steps(sched, expect, tmp_path, fake_model_paths):
    values = values_for("sdxl_lora", {**sched}, fake_model_paths)
    res = build("sdxl_lora", values, tmp_path / "r")
    assert any(expect in e for e in res["errors"]), res["errors"]


def test_cache_te_outputs_autofixes_unet_only(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_lora",
        {
            "max_train_epochs": 1,
            "cache_text_encoder_outputs": True,
            "network_train_unet_only": False,
        },
        fake_model_paths,
    )
    res = build("sdxl_lora", values, tmp_path / "r")
    assert res["errors"] == []
    assert any("network_train_unet_only" in w for w in res["warnings"])
    assert _read(res["files"]["config.toml"])["network_train_unet_only"] is True


def test_cache_te_outputs_conflicts_with_te_only(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_lora",
        {
            "max_train_epochs": 1,
            "cache_text_encoder_outputs": True,
            "network_train_text_encoder_only": True,
        },
        fake_model_paths,
    )
    res = build("sdxl_lora", values, tmp_path / "r")
    assert any("network_train_text_encoder_only" in e for e in res["errors"])


def test_fused_backward_pass_requires_adafactor(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_finetune",
        {
            "max_train_epochs": 1,
            "fused_backward_pass": True,
            "optimizer_type": "AdamW8bit",
        },
        fake_model_paths,
    )
    res = build("sdxl_finetune", values, tmp_path / "r")
    assert any("Adafactor" in e for e in res["errors"])


def test_fused_backward_pass_requires_no_grad_accumulation(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_finetune",
        {
            "max_train_epochs": 1,
            "fused_backward_pass": True,
            "optimizer_type": "Adafactor",
            "gradient_accumulation_steps": 4,
        },
        fake_model_paths,
    )
    res = build("sdxl_finetune", values, tmp_path / "r")
    assert any("gradient_accumulation_steps = 1" in e for e in res["errors"])


def test_anima_blocks_to_swap_upper_bound(tmp_path, fake_model_paths):
    values = values_for(
        "anima_lora",
        {"max_train_epochs": 1, "blocks_to_swap": 27},
        fake_model_paths,
    )
    res = build("anima_lora", values, tmp_path / "r")
    assert any("at most 26" in e for e in res["errors"])


@pytest.mark.parametrize(
    "flag", ["unsloth_offload_checkpointing", "cpu_offload_checkpointing"]
)
def test_anima_blocks_to_swap_excludes_offload_checkpointing(
    flag, tmp_path, fake_model_paths
):
    values = values_for(
        "anima_lora",
        {"max_train_epochs": 1, "blocks_to_swap": 10, flag: True},
        fake_model_paths,
    )
    res = build("anima_lora", values, tmp_path / "r")
    assert any("cannot be combined" in e for e in res["errors"])


def test_anima_xformers_autofixes_split_attn(tmp_path, fake_model_paths):
    values = values_for(
        "anima_lora",
        {"max_train_epochs": 1, "attn_mode": "xformers"},
        fake_model_paths,
    )
    res = build("anima_lora", values, tmp_path / "r")
    assert res["errors"] == []
    assert any("split_attn" in w for w in res["warnings"])
    assert _read(res["files"]["config.toml"])["split_attn"] is True


def test_anima_compile_and_torch_compile_are_exclusive(tmp_path, fake_model_paths):
    values = values_for(
        "anima_lora",
        {"max_train_epochs": 1, "compile": True, "torch_compile": True},
        fake_model_paths,
    )
    res = build("anima_lora", values, tmp_path / "r")
    assert any("mutually exclusive" in e for e in res["errors"])


def test_user_output_dir_is_overridden_with_a_warning(tmp_path, fake_model_paths):
    values = values_for(
        "sdxl_lora",
        {"max_train_epochs": 1, "output_dir": "C:\\elsewhere"},
        fake_model_paths,
    )
    res = build("sdxl_lora", values, tmp_path / "r")
    assert any("managed by LunarTrain" in w for w in res["warnings"])
    cfg = _read(res["files"]["config.toml"])
    assert Path(cfg["output_dir"]) == Path(values["train_dir"])


# ---------------------------------------------------------------- fresh form


@pytest.mark.parametrize("mode", list(MODES))
def test_epochs_is_defaulted_and_steps_is_not(mode):
    """A fresh form must not report an error for something it can default."""
    from app.schema import defaults_for

    d = defaults_for(mode)
    assert d["max_train_epochs"] == 10
    assert d["max_train_steps"] is None


@pytest.mark.parametrize("mode", list(MODES))
def test_fresh_defaults_only_report_what_the_user_must_supply(
    mode, tmp_path, fake_model_paths
):
    """With nothing but the schema defaults, only the real paths are missing."""
    from app.schema import defaults_for

    values = dict(defaults_for(mode))
    res = build(mode, values, tmp_path / "r")

    required = {"pretrained_model_name_or_path", "train_dir"}
    if mode.startswith("anima"):
        required |= {"qwen3", "vae"}
    assert len(res["errors"]) == len(required), res["errors"]
    for key in required:
        assert any(key in e for e in res["errors"]), (key, res["errors"])
    assert not any("max_train_epochs" in e for e in res["errors"]), res["errors"]

    # Filling exactly those paths in clears every error.
    values = values_for(mode, values, fake_model_paths)
    res2 = build(mode, values, tmp_path / "r2")
    assert res2["errors"] == [], res2["errors"]


# ------------------------------------------------- translated kohya_ss presets
# These two follow kohya_ss GUI configs field by field. They name no paths, so
# the fixture's are filled in before building.

SHARED_EXPECTED = {
    "optimizer_type": "Prodigy",
    "learning_rate": 1.0,
    "unet_lr": 1.0,
    "text_encoder_lr": 1.0,
    "lr_scheduler": "constant",
    "max_grad_norm": 1.0,
    "network_dim": 128,
    "gradient_accumulation_steps": 1,
    "gradient_checkpointing": True,
    "cache_latents": True,
    "save_model_as": "safetensors",
    "save_precision": "bf16",
    "save_every_n_epochs": 1,
    "loss_type": "l2",
    "prior_loss_weight": 1.0,
    "sample_every_n_epochs": 1,
    "persistent_data_loader_workers": None,   # must be absent
    "cache_latents_to_disk": None,
    "cache_text_encoder_outputs": None,
}

PRODIGY_ARGS = [
    "decouple=True", "weight_decay=0.01", "d_coef=1",
    "use_bias_correction=True", "betas=0.9,0.99",
]


def _load_translated(mode, paths):
    preset = load_preset(NEW_PRESETS[mode], builtin=True)
    assert preset["mode"] == mode
    assert preset["warnings"] == [], preset["warnings"]
    values = dict(preset["values"])
    values["train_dir"] = str(Path(paths["images"]).parent)
    values["pretrained_model_name_or_path"] = paths["model"]
    values["sample_prompts"] = "a red apple --w 1024 --h 1024 --d 1 --l 4 --s 20"
    if mode.startswith("anima"):
        values["qwen3"] = paths["qwen3"]
        values["vae"] = paths["vae"]
    return preset, values


@pytest.mark.parametrize("mode", sorted(NEW_PRESETS))
def test_translated_preset_has_no_unknown_keys(mode):
    """The real loader must not drop or rename anything in these files."""
    from app.presets import _read, BASE_DIR

    raw = _read(BASE_DIR / (NEW_PRESETS[mode] + ".toml"), True)
    assert raw["warnings"] == [], raw["warnings"]


@pytest.mark.parametrize("mode", sorted(NEW_PRESETS))
def test_translated_preset_shared_values(mode, tmp_path, fake_model_paths):
    _preset, values = _load_translated(mode, fake_model_paths)
    res = build(mode, values, tmp_path / "r")
    assert res["errors"] == [], res["errors"]

    cfg = _read(res["files"]["config.toml"])
    ds = _read(res["files"]["dataset.toml"])

    for key, want in SHARED_EXPECTED.items():
        if want is None:
            assert key not in cfg, key
        else:
            assert cfg[key] == want, (key, cfg.get(key))

    assert cfg["optimizer_args"] == PRODIGY_ARGS
    assert Path(res["command"][5]).name == "sd_launch.py"
    assert Path(res["command"][6]).name == EXPECTED_SCRIPT[mode]
    assert cfg["network_module"] == EXPECTED_NETWORK_MODULE[mode]

    # dataset: one subset from the one folder, and the shared bucket settings
    g = ds["general"]
    assert g["resolution"] == [1536, 1536]
    assert g["batch_size"] == 3
    assert g["enable_bucket"] is True
    assert g["bucket_no_upscale"] is True
    assert g["bucket_reso_steps"] == 64
    assert g["max_bucket_reso"] == 1536
    assert g["caption_extension"] == ".txt"
    entry = ds["datasets"][0]
    assert entry["shuffle_caption"] is True
    assert entry["keep_tokens"] == 0
    assert entry["subsets"] == [
        {"image_dir": fake_model_paths["images"], "num_repeats": 1}
    ]

    # noise_offset_type was "Original", so multires noise must stay off
    assert "multires_noise_iterations" not in cfg
    assert "multires_noise_discount" not in cfg
    # loss_type is l2, so no huber knobs
    for key in ("huber_c", "huber_schedule", "huber_scale"):
        assert key not in cfg
    # every GUI zero that means "off"
    for key in ("max_train_steps", "save_every_n_steps", "sample_every_n_steps",
                "lr_warmup_steps", "network_dropout", "scale_weight_norms",
                "adaptive_noise_scale", "ip_noise_gamma", "v_pred_like_loss",
                "vae_batch_size", "blocks_to_swap"):
        assert key not in cfg, key
    # the sample prompt is written verbatim, on one line
    prompts = Path(cfg["sample_prompts"]).read_text(encoding="utf-8")
    assert len(prompts.strip().splitlines()) == 1
    assert "--w 1024 --h 1024 --d 1 --l 4 --s 20" in prompts


def test_translated_sdxl_vpred_preset(tmp_path, fake_model_paths):
    _preset, values = _load_translated("sdxl_vpred_lora", fake_model_paths)
    res = build("sdxl_vpred_lora", values, tmp_path / "r")
    assert res["errors"] == []
    cfg = _read(res["files"]["config.toml"])
    ds = _read(res["files"]["dataset.toml"])

    assert cfg["max_train_epochs"] == 31
    assert cfg["network_alpha"] == 72
    assert cfg["mixed_precision"] == "bf16"
    assert cfg["v_parameterization"] is True
    # The config does not use zero terminal SNR even though the mode
    # defaults it on, so the preset has to switch it back off.
    assert "zero_terminal_snr" not in cfg
    assert cfg["no_half_vae"] is True
    assert cfg["sdpa"] is True
    assert cfg["min_snr_gamma"] == 5.0
    assert cfg["noise_offset"] == pytest.approx(0.0357)
    assert cfg["max_token_length"] == 225
    assert cfg["seed"] == 789456
    assert cfg["max_data_loader_n_workers"] == 1
    assert cfg["output_name"] == "sdxl_vpred_lora"
    assert cfg["sample_sampler"] == "euler_a"
    assert ds["general"]["min_bucket_reso"] == 512
    assert ds["datasets"][0]["caption_dropout_rate"] == pytest.approx(0.05)
    # Anima-only knobs must not leak in
    for key in ("timestep_sampling", "attn_mode", "logit_mean", "mode_scale"):
        assert key not in cfg


def test_translated_anima_preset(tmp_path, fake_model_paths):
    _preset, values = _load_translated("anima_lora", fake_model_paths)
    res = build("anima_lora", values, tmp_path / "r")
    assert res["errors"] == []
    cfg = _read(res["files"]["config.toml"])
    ds = _read(res["files"]["dataset.toml"])

    assert cfg["max_train_epochs"] == 37
    assert cfg["network_alpha"] == 96
    assert cfg["mixed_precision"] == "fp16"
    assert cfg["timestep_sampling"] == "sigmoid"
    assert cfg["discrete_flow_shift"] == 1.0
    assert cfg["sigmoid_scale"] == 1.0
    assert cfg["weighting_scheme"] == "logit_normal"
    assert cfg["logit_mean"] == 0.0
    assert cfg["logit_std"] == 1.0
    assert cfg["mode_scale"] == pytest.approx(1.29)
    assert cfg["attn_mode"] == "torch"
    # The GUI only sends network_train_unet_only when text_encoder_lr is 0.
    # This config trains the Qwen3 LoRA too, so the flag must not be emitted
    # even though LunarTrain's Anima default would turn it on.
    assert "network_train_unet_only" not in cfg
    assert cfg["text_encoder_lr"] == 1.0
    # anima_train_network.py refuses to train the TE LoRA while caching its
    # outputs, so caching has to stay off for this preset to be runnable.
    assert "cache_text_encoder_outputs" not in cfg
    assert cfg["qwen3_max_token_length"] == 512
    assert cfg["t5_max_token_length"] == 512
    assert cfg["max_data_loader_n_workers"] == 0
    assert cfg["output_name"] == "anima_lora"
    assert ds["general"]["min_bucket_reso"] == 256
    # noise_offset was 0, so it stays off here
    assert "noise_offset" not in cfg
    assert "min_snr_gamma" not in cfg
    assert "seed" not in cfg
    assert "split_attn" not in cfg
    assert "compile" not in cfg
    assert "vae_disable_cache" not in cfg
    # the generic --xformers field is not passed for Anima
    assert "xformers" not in cfg
    # anima_train_network.py never reads --sample_sampler, so it is not set
    assert "sample_sampler" not in cfg
    # SDXL-only knobs must not leak in
    for key in ("sdpa", "no_half_vae", "max_token_length", "v_parameterization"):
        assert key not in cfg


@pytest.mark.parametrize("text, written", [
    ("0.05", 0.05), ("5%", 0.05), ("100", 100), ("100.0", 100), ("0", 0.0),
])
def test_warmup_is_written_as_a_number(tmp_path, fake_model_paths, text, written):
    # sd-scripts takes config.toml values as they stand, and does arithmetic on
    # this one, so text would crash the run as training starts.
    _preset, values = _load_translated("sdxl_vpred_lora", fake_model_paths)
    res = build("sdxl_vpred_lora", {**values, "lr_warmup_steps": text}, tmp_path / "r")
    assert res["errors"] == []
    value = _read(res["files"]["config.toml"])["lr_warmup_steps"]
    assert value == written and type(value) is type(written)


@pytest.mark.parametrize("text", ["soon", "-5", "nan"])
def test_a_warmup_that_is_not_a_number_is_an_error(tmp_path, fake_model_paths, text):
    _preset, values = _load_translated("sdxl_vpred_lora", fake_model_paths)
    res = build("sdxl_vpred_lora", {**values, "lr_warmup_steps": text}, tmp_path / "r")
    assert any("Warm-up" in error for error in res["errors"])
