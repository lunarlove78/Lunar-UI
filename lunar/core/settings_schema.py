"""What the Settings tab shows, and how each key is edited.

``config/defaults.yaml`` is the source of truth for *values*; this module is
the source of truth for *presentation*: which section a key belongs to, what
kind of control edits it, what the legal range is, and whether changing it
only takes effect after a restart.

Every key listed here must exist in ``defaults.yaml``; every key in
``defaults.yaml`` must either be listed here or be named in
:data:`NOT_USER_FACING`. ``tests/test_settings_schema.py`` enforces both, so
a new default cannot quietly go missing from the UI.
"""

from __future__ import annotations

from typing import Any

#: section id -> label, in the order the UI lists them
SECTIONS: tuple[tuple[str, str], ...] = (
    ("saving", "Saving images"),
    ("sd", "Stable Diffusion"),
    ("sampling", "Sampling"),
    ("vram", "VRAM & memory"),
    ("training", "Training"),
    ("performance", "Performance"),
    ("live_previews", "Live previews"),
    ("extra_networks", "Extra networks"),
    ("ui", "User interface"),
    ("tagcomplete", "Tag autocomplete"),
    ("tagger", "Tagger"),
    ("browser", "Image browser"),
    ("server", "Server"),
)

#: keys in defaults.yaml that are deliberately not editable as a generic row.
#: The three theme keys are all handled by the theme editor in the User
#: interface section instead: ``ui.theme`` is legacy and read-only now, and the
#: other two are structured data no generic control could edit. The two
#: gen-preset keys are the same kind of thing, edited by the preset bar in the
#: tab strip; the per-tab leaves are listed too because that is what a
#: non-empty mapping in defaults.yaml flattens to.
NOT_USER_FACING: frozenset[str] = frozenset(
    {
        "ui.theme",
        "ui.theme_colors",
        "ui.theme_presets",
        "ui.gen_presets",
        "ui.gen_preset_default",
        "ui.gen_preset_default.txt2img",
        "ui.gen_preset_default.img2img",
        "ui.gen_preset_default.inpaint",
        "ui.tagger_presets",
        "ui.tagger_preset_default",
        "ui.resize_presets",
        "ui.resize_preset_default",
        # The Tagger's own tab owns the rest of the tagger: block. Only the
        # handful of rows below are worth a place in Settings -- the operators,
        # the prompt controls and the four minor thresholds are edited where
        # they are used, next to the preview that shows what they do.
        "tagger.furry.include_rating",
        "tagger.furry.max_seqlen",
        "tagger.anime.copyright_threshold",
        "tagger.anime.style_threshold",
        "tagger.anime.meta_threshold",
        "tagger.anime.rating_threshold",
        "tagger.anime.include_rating",
        "tagger.taggerine.threshold",
        "tagger.taggerine.max_size",
        "tagger.caption.type",
        "tagger.caption.length",
        "tagger.caption.temperature",
        "tagger.caption.top_p",
        "tagger.caption.greedy",
        "tagger.operators.underscores_to_spaces",
        "tagger.operators.lowercase",
        "tagger.operators.dedupe",
        "tagger.operators.sort",
        "tagger.combine.order",
    }
)

#: the background tints, in display order. A theme re-tints the background
#: surfaces only; nothing else about the UI changes with it.
THEMES: tuple[str, ...] = ("lunar", "warm", "blue", "violet")

#: what ``ui.theme`` means when it is missing or unrecognised
DEFAULT_THEME: str = "lunar"

#: names that are no longer themes but still name one. ``"dark"`` is what the
#: single original theme was called before it was called warm.
_LEGACY_THEMES: dict[str, str] = {"dark": "warm"}


def normalise_theme(value: Any) -> str:
    """Coerce a stored ``ui.theme`` into one of :data:`THEMES`.

    An old ``user.yaml`` saying ``theme: dark`` must keep working, so that one
    name still reads as warm. Anything else we do not recognise reads as lunar,
    the theme the UI ships on.
    """
    if not isinstance(value, str):
        return DEFAULT_THEME
    name = value.strip().lower()
    if name in THEMES:
        return name
    return _LEGACY_THEMES.get(name, DEFAULT_THEME)


def _item(
    key: str,
    label: str,
    section: str,
    type: str,
    **extra: Any,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "key": key,
        "label": label,
        "section": section,
        "type": type,
    }
    for name in ("choices", "min", "max", "step", "help", "restart"):
        if name in extra and extra[name] is not None:
            item[name] = extra[name]
    return item


#: every user-facing key, in display order within its section
ITEMS: tuple[dict[str, Any], ...] = (
    # -- Saving images ------------------------------------------------------
    _item(
        "paths.outputs",
        "Output directory",
        "saving",
        "path",
        help=(
            "Where generated images are written. Either relative to the "
            "Lunar folder, or an absolute path on any drive."
        ),
        restart=True,
    ),
    _item(
        "paths.outputs_saved",
        "Saved directory",
        "saving",
        "path",
        help="Where Save copies an image to, keeping the day folder it came from.",
    ),
    _item(
        "saving.always_jpg",
        "Always save as JPG",
        "saving",
        "bool",
        help=(
            "Write every image as JPEG instead of PNG. The parameters move "
            "into EXIF, which PNG Info still reads. Grids are JPEG either way."
        ),
    ),
    _item(
        "saving.jpg_quality",
        "JPG quality",
        "saving",
        "int",
        min=1,
        max=100,
        step=1,
        help="Quality of every JPEG written, including X/Y/Z grids. A1111 uses 92.",
    ),
    # -- Stable Diffusion ---------------------------------------------------
    _item(
        "paths.models_root",
        "Secondary main models folder",
        "sd",
        "path",
        restart=True,
        help=(
            "A second models folder laid out like models/ (checkpoints, "
            "diffusion_models or unet, text_encoders or clip, lora, vae, "
            "embeddings, upscale, taesd, tags, taggers). Searched in addition "
            "to the folders below. Downloads still go to the folders below."
        ),
    ),
    _item(
        "paths.checkpoints",
        "Checkpoints directory",
        "sd",
        "path",
        restart=True,
    ),
    _item(
        "paths.diffusion_models",
        "Diffusion models directory",
        "sd",
        "path",
        restart=True,
        help=(
            "Split diffusion models (a UNet on its own). These need a text "
            "encoder and a VAE picked alongside them."
        ),
    ),
    _item(
        "paths.text_encoders",
        "Text encoders directory",
        "sd",
        "path",
        restart=True,
        help="Standalone text encoders, for use with a split diffusion model.",
    ),
    _item("paths.vae", "VAE directory", "sd", "path", restart=True),
    _item("paths.upscale", "Upscalers directory", "sd", "path", restart=True),
    _item("paths.taesd", "TAESD directory", "sd", "path", restart=True),
    _item(
        "engine.clip_skip",
        "Clip skip",
        "sd",
        "int",
        min=1,
        max=12,
        step=1,
        help="Which CLIP layer to stop at. 1 is the last layer, 2 is A1111's default.",
    ),
    _item(
        "engine.emphasis",
        "Emphasis mode",
        "sd",
        "choice",
        choices=["original", "no_norm", "comfy"],
        help="How (word:1.3) is applied. 'original' is A1111's.",
    ),
    _item(
        "engine.prediction",
        "Force prediction type",
        "sd",
        "choice",
        choices=["auto", "eps", "v_pred"],
        help="Override the checkpoint's own marker keys.",
        restart=True,
    ),
    _item(
        "engine.ztsnr",
        "Zero terminal SNR",
        "sd",
        "choice",
        choices=["auto", "on", "off"],
        restart=True,
    ),
    # -- Sampling -----------------------------------------------------------
    _item("engine.sampler", "Default sampling method", "sampling", "str"),
    _item("engine.scheduler", "Default schedule type", "sampling", "str"),
    _item("engine.steps", "Default steps", "sampling", "int", min=1, max=150, step=1),
    _item(
        "engine.cfg_scale",
        "Default CFG scale",
        "sampling",
        "float",
        min=1.0,
        max=30.0,
        step=0.5,
    ),
    _item("engine.width", "Default width", "sampling", "int", min=64, max=4096, step=8),
    _item(
        "engine.height", "Default height", "sampling", "int", min=64, max=4096, step=8
    ),
    _item(
        "engine.rng_source",
        "Random number generator source",
        "sampling",
        "choice",
        choices=["gpu", "cpu", "nv"],
        help="'cpu' makes results identical across different GPUs.",
    ),
    _item(
        "engine.ensd",
        "Eta noise seed delta",
        "sampling",
        "int",
        min=0,
        max=2**31 - 1,
        step=1,
        help="Leave at 0 unless you are reproducing an old image.",
    ),
    # -- VRAM & memory ------------------------------------------------------
    _item(
        "engine.keep_previous_model",
        "Keep previous model in RAM",
        "vram",
        "bool",
        help=(
            "When you switch model, keep the one you left in system RAM "
            "instead of releasing it, so switching back does not read it off "
            "disk again. One model at a time, and only while enough RAM "
            "stays free."
        ),
    ),
    _item(
        "performance.vram_mode",
        "VRAM mode",
        "vram",
        "choice",
        choices=["auto", "high", "normal", "low", "novram", "cpu"],
        restart=True,
    ),
    _item(
        "performance.max_vram_gb",
        "VRAM ceiling (GB)",
        "vram",
        "float",
        min=0.0,
        max=192.0,
        step=0.5,
        help="0 = no cap. Past the cap a job reports an out-of-memory error.",
        restart=True,
    ),
    _item(
        "performance.vram_warn_percent",
        "Warn above (% of VRAM)",
        "vram",
        "float",
        min=0.0,
        max=100.0,
        step=1.0,
        help="0 = never warn.",
    ),
    _item(
        "performance.weight_dtype",
        "UNet weight precision",
        "vram",
        "choice",
        choices=["auto", "fp16", "bf16", "fp8_e4m3fn", "fp8_e5m2"],
        restart=True,
    ),
    _item(
        "performance.vae_dtype",
        "VAE precision",
        "vram",
        "choice",
        choices=["auto", "fp16", "bf16", "fp32"],
        restart=True,
    ),
    _item(
        "performance.reserve_vram_gb",
        "Reserve for other applications (GB)",
        "vram",
        "float",
        min=0.0,
        max=32.0,
        step=0.25,
        help=(
            "VRAM comfy must leave free. Raised automatically to match the "
            "VRAM ceiling when one is set."
        ),
        restart=True,
    ),
    _item(
        "performance.tiled_vae_fallback",
        "Retry VAE decode tiled on OOM",
        "vram",
        "bool",
    ),
    _item(
        "performance.tiled_vae_threshold_px",
        "Tile the VAE above (pixels)",
        "vram",
        "int",
        min=0,
        max=64 * 1024 * 1024,
        step=65536,
        help="2359296 is 1536x1536. 0 = decide from the memory estimate only.",
    ),
    _item(
        "performance.free_unet_for_vae",
        "Unload the UNet for a large VAE pass",
        "vram",
        "bool",
        help="Moves it to system RAM when the VAE would not otherwise fit.",
    ),
    _item(
        "performance.log_vram_stages",
        "Log VRAM at every stage",
        "vram",
        "bool",
        help="Diagnostic: writes allocated/reserved/free at each step of a job.",
    ),
    # -- Training -----------------------------------------------------------
    _item(
        "training.vram_policy",
        "When training needs VRAM",
        "training",
        "choice",
        choices=["unload", "warn"],
        help="unload moves or stops generation and tagger work. warn only tells you.",
    ),
    _item(
        "training.min_free_vram_gb",
        "Card counts as full below (GB free)",
        "training",
        "float",
        min=0.0,
        max=32.0,
        step=0.25,
    ),
    _item(
        "training.gen_reserve_gb",
        "Keep free for training while generating (GB)",
        "training",
        "float",
        min=0.0,
        max=64.0,
        step=0.5,
    ),
    _item(
        "training.min_job_vram_gb",
        "Free VRAM a new job needs during training (GB)",
        "training",
        "float",
        min=0.0,
        max=64.0,
        step=0.5,
    ),
    _item(
        "training.stop_job_after_s",
        "Stop a running job once the card stays full for (seconds)",
        "training",
        "int",
        min=1,
        max=600,
        step=1,
    ),
    # -- Performance --------------------------------------------------------
    _item(
        "performance.attention",
        "Attention implementation",
        "performance",
        "choice",
        choices=["auto", "sdpa", "sage"],
        help="SageAttention is used when installed; it is never installed for you.",
        restart=True,
    ),
    _item(
        "performance.channels_last",
        "channels_last memory format",
        "performance",
        "bool",
        help="Costs 4-5% on an RTX 5090; benchmark before turning it on.",
        restart=True,
    ),
    _item(
        "performance.torch_compile", "torch.compile the UNet", "performance", "bool",
        restart=True,
    ),
    _item(
        "performance.fast_fp8_matmul",
        "Fast fp8 matmul",
        "performance",
        "bool",
        help=(
            "Runs fp8 weights on the fp8 tensor cores (RTX 40/50) instead of "
            "upcasting them. Only does anything with an fp8 weight dtype or "
            "an fp8 checkpoint."
        ),
        restart=True,
    ),
    _item(
        "performance.fast_fp16_accumulation",
        "Fast fp16 accumulation",
        "performance",
        "bool",
        help="Faster fp16 matmuls on GeForce cards; can cost a little quality.",
        restart=True,
    ),
    _item("performance.allow_tf32", "Allow TF32 matmuls", "performance", "bool", restart=True),
    _item(
        "performance.cudnn_benchmark",
        "cuDNN benchmark",
        "performance",
        "bool",
        help="Off: the first job would pay ~80 s and ~12 GB of autotune.",
        restart=True,
    ),
    _item(
        "performance.cuda_alloc_conf",
        "PYTORCH_CUDA_ALLOC_CONF",
        "performance",
        "str",
        help="auto | native | passed through verbatim.",
        restart=True,
    ),
    # -- Live previews ------------------------------------------------------
    _item(
        "ui.live_preview",
        "Live preview method",
        "live_previews",
        "choice",
        choices=["none", "taesd", "latent2rgb"],
    ),
    _item(
        "ui.live_preview_every",
        "Show a preview every N steps",
        "live_previews",
        "int",
        min=1,
        max=50,
        step=1,
    ),
    _item(
        "ui.taesd_autodownload",
        "Download the TAESD decoder when missing",
        "live_previews",
        "bool",
        help="Turn off to stay fully offline; previews fall back to latent2rgb.",
    ),
    # -- Extra networks -----------------------------------------------------
    _item(
        "ui.extra_networks_default_multiplier",
        "Default LoRA weight",
        "extra_networks",
        "float",
        min=0.0,
        max=2.0,
        step=0.05,
        help="Used when a card has no preferred weight of its own.",
    ),
    _item("paths.lora", "LoRA directory", "extra_networks", "path", restart=True),
    _item(
        "paths.embeddings",
        "Embeddings directory",
        "extra_networks",
        "path",
        restart=True,
    ),
    _item(
        "validation.lora_folder",
        "Validation LoRA folder",
        "extra_networks",
        "path",
        help="The folder the Validation tab scans for LoRAs, subfolders included.",
    ),
    # -- User interface -----------------------------------------------------
    # The palette is edited by the theme editor the Settings tab puts at the
    # top of this section, not by a row here.
    _item(
        "ui.show_hires_sampler",
        "Show the hires sampler row",
        "ui",
        "bool",
        help="Checkpoint, sampler, schedule, CFG and rescale for the hires pass.",
    ),
    _item("ui.show_hires_prompts", "Show the hires prompt boxes", "ui", "bool"),
    _item(
        "ui.show_rescale_cfg",
        "Show Rescale CFG",
        "ui",
        "bool",
        help="Off hides the Rescale CFG slider and sends 0 with every job.",
    ),
    _item(
        "ui.lora_compact",
        "Show LoRAs as a compact list",
        "ui",
        "bool",
        help="One line per file with a small picture, instead of the card grid.",
    ),
    _item(
        "ui.send_to_params",
        "Send to also copies generation settings",
        "ui",
        "bool",
        help="Steps, CFG, the sampler, the size and the seed.",
    ),
    _item(
        "ui.done_sound",
        "Play a sound when a generation finishes",
        "ui",
        "bool",
        help="Two soft notes, for a run you are not watching.",
    ),
    _item(
        "ui.done_sound_volume",
        "Finish sound volume",
        "ui",
        "int",
        min=0,
        max=100,
        step=5,
    ),
    # -- Server -------------------------------------------------------------
    _item("server.host", "Listen address", "server", "str", restart=True),
    _item("server.port", "Port", "server", "int", min=1, max=65535, step=1, restart=True),
    _item("server.listen", "Allow LAN access", "server", "bool", restart=True),
    _item("server.autolaunch_browser", "Open the browser on start", "server", "bool"),
    _item(
        "system.clear_temp_on_exit",
        "Clear temp files on exit",
        "server",
        "bool",
        help=(
            "Empty tmp/ when Lunar is closed for good. A restart is not a "
            "close: this never runs on one."
        ),
    ),
    _item(
        "system.clear_unsaved_on_exit",
        "Empty the output folder on exit",
        "server",
        "bool",
        help=(
            "Also delete every image in the output folder; only the saved folder "
            "stays. Off unless you ask for it: a closed window would otherwise take the "
            "session's pictures with it."
        ),
    ),
    _item(
        "logging.level",
        "Log level",
        "server",
        "choice",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        restart=True,
    ),
    _item(
        "engine.queue_limit",
        "Queue limit",
        "server",
        "int",
        min=1,
        max=1000,
        step=1,
        help="How many jobs may wait behind the running one.",
        restart=True,
    ),
    _item(
        "worker.start_timeout",
        "Worker start timeout (s)",
        "server",
        "float",
        min=5.0,
        max=600.0,
        step=1.0,
        restart=True,
    ),
    _item(
        "worker.heartbeat_interval",
        "Worker heartbeat interval (s)",
        "server",
        "float",
        min=1.0,
        max=600.0,
        step=1.0,
        restart=True,
    ),
    _item(
        "worker.stop_ack_timeout",
        "Stop & Unload timeout (s)",
        "server",
        "float",
        min=0.5,
        max=60.0,
        step=0.5,
        restart=True,
    ),
    # -- Tag autocomplete ---------------------------------------------------
    # The three file rows are plain strings here and dropdowns in the UI: the
    # legal values are whatever CSVs are sitting in models/tags right now,
    # which no static choice list could know. /api/tags/files fills them in.
    _item(
        "tagcomplete.enabled",
        "Complete tags while typing",
        "tagcomplete",
        "bool",
        help="Offer booru tags in the prompt boxes as you type.",
    ),
    _item(
        "tagcomplete.tag_file",
        "Tag file",
        "tagcomplete",
        "str",
        help="A CSV in models/tags. The big dumps are slower to load first time.",
    ),
    _item(
        "tagcomplete.extra_file",
        "Extra file",
        "tagcomplete",
        "str",
        help="A second, small CSV merged into the list. Blank turns it off.",
    ),
    _item(
        "tagcomplete.extra_mode",
        "Extra file position",
        "tagcomplete",
        "choice",
        choices=["before", "after"],
        help="Whether the extra file's matches come before or after the tag file's.",
    ),
    _item(
        "tagcomplete.use_dictionary",
        "Offer plain words too",
        "tagcomplete",
        "bool",
        help="Below the tag matches, English words for prose prompts.",
    ),
    _item(
        "tagcomplete.dictionary_file",
        "Dictionary file",
        "tagcomplete",
        "str",
        help="A CSV in models/tags holding the word list.",
    ),
    _item(
        "tagcomplete.chant_file",
        "Chant file",
        "tagcomplete",
        "str",
        help="A JSON file of saved prompt fragments. Blank = none.",
    ),
    _item(
        "tagcomplete.max_results",
        "Results shown",
        "tagcomplete",
        "int",
        min=1,
        max=30,
        step=1,
    ),
    _item(
        "tagcomplete.delay_ms",
        "Typing delay (ms)",
        "tagcomplete",
        "int",
        min=0,
        max=2000,
        step=10,
        help="How long to wait after a keystroke before asking the server.",
    ),
    _item(
        "tagcomplete.min_chars",
        "Minimum characters",
        "tagcomplete",
        "int",
        min=1,
        max=10,
        step=1,
    ),
    _item(
        "tagcomplete.replace_underscores",
        "Insert spaces, not underscores",
        "tagcomplete",
        "bool",
        help="blue_eyes is inserted as blue eyes, except for the faces below.",
    ),
    _item(
        "tagcomplete.underscore_exclusions",
        "Keep underscores in",
        "tagcomplete",
        "str",
        help="Comma-separated tags whose underscores are left alone, like ^_^.",
    ),
    _item(
        "tagcomplete.escape_parentheses",
        "Escape brackets",
        "tagcomplete",
        "bool",
        help="Write \\( and \\) so a tag's own brackets are not read as emphasis.",
    ),
    _item(
        "tagcomplete.append_comma",
        "Append a comma",
        "tagcomplete",
        "bool",
    ),
    _item(
        "tagcomplete.append_space",
        "Append a space",
        "tagcomplete",
        "bool",
    ),
    _item(
        "tagcomplete.frequency_sort",
        "Rank by your own use",
        "tagcomplete",
        "bool",
        help="A tag you have picked before outranks a bigger one you have not.",
    ),
    # -- Tagger -------------------------------------------------------------
    _item(
        "paths.taggers",
        "Tagger models directory",
        "tagger",
        "path",
        restart=True,
        help="Where the tagger models are downloaded to, one folder per model.",
    ),
    _item(
        "tagger.mode",
        "Default mode",
        "tagger",
        "choice",
        choices=[
            "furry",
            "anime",
            "taggerine",
            "caption",
            "furry+caption",
            "anime+caption",
            "taggerine+caption",
        ],
        help=(
            "Which model the Tagger tab starts on. furry is JTP-3 or Hydra 3.5, anime is "
            "PixAI, taggerine covers both."
        ),
    ),
    _item(
        "tagger.existing_txt",
        "When a .txt already exists",
        "tagger",
        "choice",
        choices=["skip", "overwrite", "merge"],
        help="merge unions the tags when the old file is a single tag line.",
    ),
    _item(
        "tagger.merge_position",
        "Where merged tags go",
        "tagger",
        "choice",
        choices=["append", "prepend"],
        help="On merge, whether the new tags land after the old ones or before them.",
    ),
    _item(
        "tagger.furry.threshold",
        "Furry threshold",
        "tagger",
        "float",
        min=0.0,
        max=1.0,
        step=0.01,
        help=(
            "The furry model keeps a tag when it scores at least this, when its "
            "calibration is the plain threshold. Lower means more tags."
        ),
    ),
    _item(
        "tagger.anime.general_threshold",
        "Anime general threshold",
        "tagger",
        "float",
        min=0.0,
        max=1.0,
        step=0.01,
        help="PixAI's general tags. 0.17 is the model card's operating point.",
    ),
    _item(
        "tagger.anime.character_threshold",
        "Anime character threshold",
        "tagger",
        "float",
        min=0.0,
        max=1.0,
        step=0.01,
        help="PixAI's character tags, which are held to a higher bar than general ones.",
    ),
    _item(
        "tagger.caption.max_new_tokens",
        "Caption length limit (tokens)",
        "tagger",
        "int",
        min=16,
        max=2048,
        step=16,
        help="A JoyCaption description that runs past this many tokens is cut off.",
    ),
    # -- Image browser ------------------------------------------------------
    _item(
        "browser.rescan_minutes",
        "Rescan every (minutes)",
        "browser",
        "int",
        min=0,
        max=1440,
        step=1,
        help="How often every indexed folder is walked again. 0 turns it off.",
    ),
    _item(
        "browser.threads",
        "Indexing threads",
        "browser",
        "int",
        min=1,
        max=16,
        step=1,
        help="How many files are read at once while indexing. Metadata only.",
    ),
    _item(
        "browser.watch",
        "Watch folders for changes",
        "browser",
        "bool",
        restart=True,
        help="Pick up new and edited images as they appear, without a rescan.",
    ),
)


def keys() -> tuple[str, ...]:
    return tuple(item["key"] for item in ITEMS)


def payload() -> dict[str, Any]:
    """``{"sections": [{"id", "label", "items": [...]}, ...]}``.

    Values are not included: the UI already has them from ``GET /api/settings``.
    Sections with no items are dropped rather than shown empty.
    """
    sections: list[dict[str, Any]] = []
    for section_id, label in SECTIONS:
        items = [dict(item) for item in ITEMS if item["section"] == section_id]
        if items:
            sections.append({"id": section_id, "label": label, "items": items})
    return {"sections": sections}
