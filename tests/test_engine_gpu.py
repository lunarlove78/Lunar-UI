"""End-to-end engine tests on a real GPU.

Marked ``gpu`` and skipped automatically without CUDA. They run against
random-weight SDXL checkpoints built by ``tests/make_test_models.py`` -- the
images are meaningless, but every code path that matters (arch detection,
sampling, determinism, hires, LoRA, previews, interrupts, OOM
recovery) is real.

Building the checkpoints takes a few minutes and ~13 GB in ``tmp/``; the
session fixture does it once and ``--keep-test-models`` skips the cleanup.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from conftest import requires_cuda

pytestmark = [requires_cuda, pytest.mark.gpu]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def engine():
    """A booted engine in *this* process (not the worker)."""
    from lunar.core.env import setup_env

    setup_env()
    from lunar.engine import comfy_boot, perf

    info = comfy_boot.boot()
    perf.apply()
    yield info

    from lunar.engine import models, preview, upscalers

    models.unload_all()
    preview.unload()
    upscalers.unload_models()


@pytest.fixture(scope="session")
def checkpoints(engine, request):
    """Build the synthetic checkpoints and expose them to the engine."""
    import make_test_models

    from lunar.core import paths
    from lunar.core.settings import get_settings
    from lunar.engine import models

    out_dir = paths.TMP_DIR / "test_models"
    built = make_test_models.build_all(out_dir)

    # Point the model folders at tmp/test_models for the duration.
    settings = get_settings()
    original = {
        "paths.checkpoints": settings.get("paths.checkpoints"),
        "paths.lora": settings.get("paths.lora"),
    }
    relative = out_dir.relative_to(paths.ROOT).as_posix()
    settings.update(
        {"paths.checkpoints": relative, "paths.lora": relative}, persist=False
    )
    models.refresh_all()

    yield {key: Path(value).name for key, value in built.items()}

    models.unload_all()
    settings.update(original, persist=False)
    models.refresh_all()
    if not request.config.getoption("--keep-test-models"):
        removed = make_test_models.remove_all(out_dir)
        print(f"\n[cleanup] removed {removed} synthetic checkpoint(s)")


@pytest.fixture
def base(checkpoints):
    from lunar.engine import models

    return models.load_checkpoint(checkpoints["base"])


# ---------------------------------------------------------------------------
# peak VRAM accounting
# ---------------------------------------------------------------------------
#: group -> (peak reserved bytes, the test that peaked)
PEAKS: dict[str, tuple[int, str]] = {}

#: which heading each test belongs to, by name prefix
GROUPS = (
    ("test_boot", "boot"),
    ("test_every_comfy", "boot"),
    ("test_the_sampler_list", "boot"),
    ("test_txt2img_runs", "sampling"),
    ("test_the_same_seed", "sampling"),
    ("test_a_different_seed", "sampling"),
    ("test_batch", "sampling"),
    ("test_a_variation_seed", "sampling"),
    ("test_cfg_one", "sampling"),
    ("test_rescale_cfg", "sampling"),
    ("test_hires", "hires"),
    ("test_only_one_checkpoint", "loading / arch"),
    ("test_a_lora", "lora"),
    ("test_repeating", "lora"),
    ("test_changing_the_lora", "lora"),
    ("test_a_missing_lora", "lora"),
    ("test_preview", "preview"),
    ("test_the_latent2rgb", "preview"),
    ("test_taesd", "preview"),
    ("test_progress", "preview"),
    ("test_a_soft_interrupt", "interrupt / oom / vram"),
    ("test_the_worker_survives", "interrupt / oom / vram"),
    ("test_a_vram_cap", "interrupt / oom / vram"),
    ("test_the_pipeline_reports_vram", "interrupt / oom / vram"),
    ("test_the_tiled_vae", "interrupt / oom / vram"),
)


def _group_for(name: str) -> str:
    for prefix, group in GROUPS:
        if name.startswith(prefix):
            return group
    return "loading / arch"


@pytest.fixture(autouse=True)
def record_peak_vram(request):
    """Track the high-water mark per group, so the audit can quote it."""
    import torch

    torch.cuda.reset_peak_memory_stats(0)
    yield
    peak = int(torch.cuda.max_memory_reserved(0))
    group = _group_for(request.node.name)
    if peak > PEAKS.get(group, (0, ""))[0]:
        PEAKS[group] = (peak, request.node.name)


@pytest.fixture(scope="session", autouse=True)
def report_peaks():
    yield
    if not PEAKS:
        return
    print("\n\n=== peak VRAM reserved, per group ===")
    for group, (peak, test) in sorted(PEAKS.items(), key=lambda kv: -kv[1][0]):
        print(f"  {group:<24}{peak / 1024**3:>6.2f} GB   ({test})")


def run(request_kwargs, emit=None, interrupt=None):
    from lunar.engine.pipeline import Txt2ImgRequest, generate

    defaults = dict(
        prompt="a test",
        negative_prompt="bad",
        steps=4,
        width=1024,
        height=1024,
        cfg_scale=5.0,
        seed=1234,
        save=False,
    )
    defaults.update(request_kwargs)
    return generate(Txt2ImgRequest(**defaults), emit=emit, interrupt=interrupt)


# ---------------------------------------------------------------------------
# boot
# ---------------------------------------------------------------------------
def test_boot_picks_high_vram_on_a_big_card(engine):
    if engine["vram_total"] >= 20 * 1024**3:
        assert engine["vram_mode"] == "high"
    assert engine["attention"] in ("sdpa", "sage")


def test_every_comfy_folder_stays_inside_the_root(engine):
    import folder_paths

    from lunar.core import paths

    for name, (directories, _) in folder_paths.folder_names_and_paths.items():
        for directory in directories:
            assert paths.is_inside_root(directory), f"{name} -> {directory}"
    for directory in (
        folder_paths.output_directory,
        folder_paths.temp_directory,
        folder_paths.input_directory,
        folder_paths.user_directory,
    ):
        assert paths.is_inside_root(directory), directory


def test_the_sampler_list_is_comfys_plus_ours(engine):
    from lunar.engine import samplers

    names = samplers.sampler_names()
    assert "euler" in names and "dpmpp_2m" in names and "uni_pc" in names
    assert "align_your_steps" in samplers.scheduler_names()


# ---------------------------------------------------------------------------
# loading and arch detection
# ---------------------------------------------------------------------------
def test_the_eps_checkpoint_is_detected_as_sdxl_eps(base):
    assert base.arch.name == "sdxl"
    assert base.arch.prediction == "eps"
    assert base.arch.ztsnr is False


def test_the_vpred_checkpoint_is_detected_from_its_marker_keys(checkpoints):
    from lunar.engine import models

    loaded = models.load_checkpoint(checkpoints["vpred"])
    assert loaded.arch.name == "sdxl"
    assert loaded.arch.prediction == "v_pred"
    assert loaded.arch.ztsnr is True, "the ztsnr key should switch on ZTSNR"


def test_forcing_the_prediction_type_overrides_the_checkpoint(base):
    from lunar.engine import archs

    forced = archs.apply_overrides(base.model, prediction="v_pred")
    assert archs.prediction_type(forced) == "v_pred"
    assert archs.prediction_type(base.model) == "eps", "the original is untouched"


def test_forcing_ztsnr_rescales_the_sigmas(base):
    from lunar.engine import archs

    forced = archs.apply_overrides(base.model, ztsnr="on")
    assert archs.has_ztsnr(forced) is True


def test_a_checkpoint_hash_is_ten_hex_characters(base):
    from lunar.engine import models

    digest = models.ensure_hash(base)
    assert len(digest) == 10 and all(c in "0123456789abcdef" for c in digest)


def test_the_hash_is_cached_and_the_second_call_is_instant(base):
    from lunar.engine import models

    first = models.short_hash(base.path)
    started = time.time()
    second = models.short_hash(base.path)
    assert first == second
    assert time.time() - started < 0.5, "the second hash should come from the cache"


def test_switching_checkpoints_unloads_the_previous_one(checkpoints):
    import torch

    from lunar.engine import models

    models.load_checkpoint(checkpoints["base"])
    models.load_checkpoint(checkpoints["vpred"])
    assert models.current_name() == checkpoints["vpred"]
    torch.cuda.synchronize()


def test_only_one_checkpoint_is_resident_after_a_switch(checkpoints):
    """Two checkpoints must never share the card.

    Generating first is deliberate: it is the LoRA-patched clone and the
    conditioning caches built during a real job that used to survive the
    switch, not the freshly loaded weights.
    """
    import torch

    from lunar.engine import models, vram

    models.unload_all()
    torch.cuda.empty_cache()

    first = models.load_checkpoint(checkpoints["base"])
    assert run({"steps": 2, "checkpoint": first.name})["status"] == "completed"
    torch.cuda.synchronize()
    after_first = torch.cuda.memory_allocated(0)

    second = models.load_checkpoint(checkpoints["vpred"])
    assert run({"steps": 2, "checkpoint": second.name})["status"] == "completed"
    torch.cuda.synchronize()
    after_second = torch.cuda.memory_allocated(0)

    assert models.current_name() == checkpoints["vpred"]
    assert first.model is None, "the previous checkpoint was not released"
    assert first.base_model is None and first.clip is None
    print(
        f"\n[switch] {after_first / vram.GB:.2f} GB resident after the first, "
        f"{after_second / vram.GB:.2f} GB after the switch"
    )
    assert after_second <= after_first * 1.35 + 0.5 * vram.GB, (
        f"{after_second / vram.GB:.2f} GB resident after switching from "
        f"{after_first / vram.GB:.2f} GB: both checkpoints are still on the card"
    )


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sampler, scheduler",
    [
        ("euler", "normal"),
        ("dpmpp_2m", "karras"),
        ("euler_cfg_pp", "sgm_uniform"),
        ("dpmpp_2m", "align_your_steps"),
    ],
)
def test_txt2img_runs_for_several_sampler_and_schedule_combinations(
    base, sampler, scheduler
):
    result = run(
        {"sampler": sampler, "scheduler": scheduler, "steps": 20, "checkpoint": base.name}
    )
    assert result["status"] == "completed"
    assert len(result["images"]) == 1


def test_the_same_seed_produces_identical_pixels(base):
    import numpy as np

    first = run({"seed": 777, "save": True, "checkpoint": base.name})
    second = run({"seed": 777, "save": True, "checkpoint": base.name})
    assert first["status"] == second["status"] == "completed"

    from PIL import Image

    a = np.array(Image.open(first["images"][0]["path"]))
    b = np.array(Image.open(second["images"][0]["path"]))
    assert np.array_equal(a, b), "identical parameters must give identical bytes"


def test_a_different_seed_produces_different_pixels(base):
    import numpy as np
    from PIL import Image

    first = run({"seed": 1, "save": True, "checkpoint": base.name})
    second = run({"seed": 2, "save": True, "checkpoint": base.name})
    a = np.array(Image.open(first["images"][0]["path"]))
    b = np.array(Image.open(second["images"][0]["path"]))
    assert not np.array_equal(a, b)


def test_batch_size_two_gives_two_images_with_consecutive_seeds(base):
    result = run({"batch_size": 2, "seed": 500, "checkpoint": base.name})
    assert len(result["images"]) == 2
    assert result["seeds"] == [500, 501]


def test_batch_count_runs_several_batches(base):
    result = run({"batch_count": 2, "batch_size": 1, "seed": 10, "checkpoint": base.name})
    assert len(result["images"]) == 2
    assert result["seeds"] == [10, 11]


def test_a_variation_seed_changes_the_result(base):
    import numpy as np
    from PIL import Image

    plain = run({"seed": 9, "save": True, "checkpoint": base.name})
    varied = run(
        {
            "seed": 9,
            "subseed": 4242,
            "subseed_strength": 0.5,
            "save": True,
            "checkpoint": base.name,
        }
    )
    a = np.array(Image.open(plain["images"][0]["path"]))
    b = np.array(Image.open(varied["images"][0]["path"]))
    assert not np.array_equal(a, b)


def test_cfg_one_still_produces_an_image(base):
    # cfg == 1 makes comfy skip the uncond pass entirely
    assert run({"cfg_scale": 1.0, "checkpoint": base.name})["status"] == "completed"


def test_rescale_cfg_runs(base):
    result = run({"rescale_cfg": 0.7, "cfg_scale": 9.0, "checkpoint": base.name})
    assert result["status"] == "completed"


# ---------------------------------------------------------------------------
# hires fix
# ---------------------------------------------------------------------------
def test_hires_fix_with_a_latent_upscaler(base):
    result = run(
        {
            "enable_hr": True,
            "hr_upscaler": "Latent",
            "hr_scale": 1.5,
            "hr_denoising_strength": 0.5,
            "hr_steps": 4,
            "save": True,
            "checkpoint": base.name,
        }
    )
    assert result["status"] == "completed"

    from PIL import Image

    image = Image.open(result["images"][0]["path"])
    assert image.size == (1536, 1536)


def test_hires_to_1800_square_finishes_and_reports_its_peak(base):
    """The size that used to stall at 100% VRAM with no error ever raised."""
    import torch

    from lunar.engine import vram

    torch.cuda.reset_peak_memory_stats(0)
    started = time.time()
    result = run(
        {
            "enable_hr": True,
            "hr_upscaler": "Latent",
            "hr_resize_x": 1800,
            "hr_resize_y": 1800,
            "hr_denoising_strength": 0.4,
            "hr_steps": 4,
            "save": True,
            "checkpoint": base.name,
        }
    )
    elapsed = time.time() - started
    assert result["status"] == "completed", result.get("error")

    from PIL import Image

    path = Path(result["images"][0]["path"])
    try:
        with Image.open(path) as image:
            assert image.size == (1800, 1800)
    finally:
        path.unlink(missing_ok=True)

    peak = torch.cuda.max_memory_reserved(0)
    print(f"\n[hires 1800] {elapsed:.1f}s, peak {peak / vram.GB:.2f} GB")


def test_hires_to_2048_square_finishes(base):
    import torch

    from lunar.engine import vram

    torch.cuda.reset_peak_memory_stats(0)
    started = time.time()
    result = run(
        {
            "enable_hr": True,
            "hr_upscaler": "Latent",
            "hr_resize_x": 2048,
            "hr_resize_y": 2048,
            "hr_denoising_strength": 0.4,
            "hr_steps": 4,
            "save": True,
            "checkpoint": base.name,
        }
    )
    elapsed = time.time() - started
    assert result["status"] == "completed", result.get("error")

    from PIL import Image

    path = Path(result["images"][0]["path"])
    try:
        with Image.open(path) as image:
            assert image.size == (2048, 2048)
    finally:
        path.unlink(missing_ok=True)

    peak = torch.cuda.max_memory_reserved(0)
    print(f"\n[hires 2048] {elapsed:.1f}s, peak {peak / vram.GB:.2f} GB")


def test_hires_infotext_records_the_upscaler_and_denoise(base):
    result = run(
        {
            "enable_hr": True,
            "hr_upscaler": "Latent (bicubic)",
            "hr_scale": 1.5,
            "hr_denoising_strength": 0.45,
            "hr_steps": 4,
            "checkpoint": base.name,
        }
    )
    text = result["infotexts"][0]
    assert "Hires upscaler: Latent (bicubic)" in text
    assert "Denoising strength: 0.45" in text


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------
def test_a_lora_in_the_prompt_is_extracted_and_applied(base, checkpoints):
    from lunar.engine import models

    name = checkpoints["lora"]
    result = run({"prompt": f"a test <lora:{Path(name).stem}:0.8>", "checkpoint": base.name})
    assert result["status"] == "completed"
    assert models.current().loras, "the LoRA should be recorded on the checkpoint"
    assert "Lora hashes:" in result["infotexts"][0]


def test_repeating_the_same_lora_set_does_not_repatch(base, checkpoints):
    from lunar.engine import models

    stem = Path(checkpoints["lora"]).stem
    run({"prompt": f"x <lora:{stem}:0.8>", "checkpoint": base.name})
    first = models.current().model
    run({"prompt": f"x <lora:{stem}:0.8>", "checkpoint": base.name})
    assert models.current().model is first, "an unchanged LoRA set should be cached"


def test_changing_the_lora_weight_rebuilds_from_the_unpatched_model(base, checkpoints):
    from lunar.engine import models

    stem = Path(checkpoints["lora"]).stem
    run({"prompt": f"x <lora:{stem}:0.8>", "checkpoint": base.name})
    first = models.current().model
    run({"prompt": f"x <lora:{stem}:0.4>", "checkpoint": base.name})
    assert models.current().model is not first


def test_a_missing_lora_is_ignored_rather_than_fatal(base):
    result = run({"prompt": "x <lora:does-not-exist:1>", "checkpoint": base.name})
    assert result["status"] == "completed"


# ---------------------------------------------------------------------------
# previews
# ---------------------------------------------------------------------------
def test_preview_events_arrive_during_sampling(base):
    import base64

    events = []
    run({"steps": 6, "checkpoint": base.name}, emit=events.append)
    previews = [e for e in events if e.get("type") == "preview"]
    assert previews, "at least one preview should have been emitted"
    payload = base64.b64decode(previews[0]["data"])
    assert payload[:2] == b"\xff\xd8", "previews are JPEG"


def test_the_latent2rgb_fallback_produces_an_image(base):
    from lunar.engine import preview

    latent_format = base.model.model.latent_format
    import torch

    latent = torch.randn(1, 4, 32, 32)
    image = preview.latent2rgb(latent, latent_format)
    assert image is not None and image.size == (32, 32)


def test_taesd_decoder_is_downloaded_or_falls_back_cleanly(base):
    from lunar.engine import preview

    latent_format = base.model.model.latent_format
    import torch

    image = preview.decode_preview(torch.randn(1, 4, 32, 32), latent_format, "taesd")
    assert image is not None, "TAESD or latent2rgb must produce something"
    if preview.taesd_path(latent_format.taesd_decoder_name).is_file():
        assert image.size == (256, 256), "TAESD decodes 8x"
    else:
        print("\n[preview] TAESD unavailable; latent2rgb fallback exercised")


def test_progress_events_carry_a_rate_and_an_eta(base):
    events = []
    run({"steps": 8, "checkpoint": base.name}, emit=events.append)
    progress = [e for e in events if e.get("type") == "progress"]
    assert progress
    assert progress[-1]["steps"] == 8
    assert progress[-1]["it_s"] > 0
    assert "eta" in progress[-1]


# ---------------------------------------------------------------------------
# interrupt, OOM, tiled VAE
# ---------------------------------------------------------------------------
def test_a_soft_interrupt_stops_within_one_step(base):
    import threading

    interrupt = threading.Event()
    events = []

    def emit(event):
        events.append(event)
        if event.get("type") == "progress" and event.get("step") == 3:
            interrupt.set()

    started = time.time()
    result = run({"steps": 60, "checkpoint": base.name}, emit=emit, interrupt=interrupt)
    elapsed = time.time() - started

    assert result["status"] == "interrupted"
    steps = [e["step"] for e in events if e.get("type") == "progress"]
    assert max(steps) <= 6, f"stopped at step {max(steps)} of 60"
    print(f"\n[interrupt] returned {elapsed:.2f}s after step 3")


#: The OOM test caps this process rather than filling the card. Exhausting a
#: real 32 GB Blackwell under the cudaMallocAsync backend does not raise a
#: clean OutOfMemoryError -- it trips an internal allocator assert -- and it
#: evicts whatever else the machine is displaying. Capping is both safer and a
#: more faithful test: it is exactly what performance.max_vram_gb does.
OOM_CAP_GB = 8.0


def test_the_worker_survives_an_out_of_memory_attempt(base):
    import torch

    from lunar.engine import models, vram

    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    baseline = torch.cuda.memory_reserved()
    fraction = min(1.0, (OOM_CAP_GB * vram.GB) / total)

    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    try:
        result = run(
            {
                "width": 2048,
                "height": 2048,
                "batch_size": 8,
                "steps": 4,
                "checkpoint": base.name,
            }
        )
        assert result["status"] in ("error", "completed")
        if result["status"] == "error":
            assert result.get("oom") is True
            print(f"\n[oom] reported under a {OOM_CAP_GB:.0f} GB cap: "
                  f"{result['error'].splitlines()[0][:90]}")
        else:
            print(f"\n[oom] finished inside the {OOM_CAP_GB:.0f} GB cap")

        peak = torch.cuda.max_memory_reserved()
        assert peak <= OOM_CAP_GB * vram.GB * 1.05, (
            f"the cap was not honoured: peaked at {peak / vram.GB:.1f} GB"
        )
    finally:
        # Hand the whole card back before anything else runs.
        torch.cuda.set_per_process_memory_fraction(1.0, 0)
        models.unload_all()
        torch.cuda.empty_cache()

    after = torch.cuda.memory_reserved()
    assert after <= baseline + 512 * 1024**2, "VRAM should return to baseline"

    # and the engine still works
    models.load_checkpoint(base.name)
    assert run({"steps": 2, "checkpoint": base.name})["status"] == "completed"


def test_a_vram_cap_is_enforced(checkpoints):
    """``performance.max_vram_gb`` must actually stop the process growing.

    Deliberately takes no model fixture: the cap is a ceiling on *total*
    process allocation, so the test has to start from a known-empty slate or
    it is really measuring whatever was still resident.
    """
    import torch

    from lunar.engine import models, vram

    models.unload_all()
    torch.cuda.empty_cache()
    already = torch.cuda.memory_allocated()
    assert already < vram.GB, f"expected a clean slate, found {already / vram.GB:.1f} GB"

    total = torch.cuda.get_device_properties(0).total_memory
    cap = 4.0 * vram.GB
    hog = []
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    try:
        with pytest.raises(torch.cuda.OutOfMemoryError):
            for _ in range(64):  # 64 x 256 MiB = 16 GB, far past the 4 GB cap
                hog.append(
                    torch.empty(128 * 1024 * 1024, dtype=torch.float16, device="cuda")
                )
        peak = torch.cuda.memory_allocated()
        assert peak <= cap * 1.05, f"grew to {peak / vram.GB:.1f} GB under a 4 GB cap"
        print(f"\n[cap] stopped at {peak / vram.GB:.2f} GB of a 4.00 GB cap")
    finally:
        hog.clear()
        torch.cuda.set_per_process_memory_fraction(1.0, 0)
        torch.cuda.empty_cache()


def test_the_pipeline_reports_vram_and_warns(base):
    """Every job carries VRAM numbers, and a low threshold trips a warning."""
    from lunar.core.settings import get_settings
    from lunar.engine import vram

    settings = get_settings()
    original = settings.get("performance.vram_warn_percent")
    settings.update({"performance.vram_warn_percent": 0.1}, persist=False)
    try:
        events = []
        result = run({"steps": 3, "checkpoint": base.name}, emit=events.append)
        assert result["vram"]["available"] is True
        assert result["vram"]["peak_reserved"] > 0

        warnings = [e for e in events if e.get("type") == "vram_warning"]
        assert warnings, "a 0.1% threshold must warn"
        assert len([w for w in warnings if w["level"] == "high"]) == 1

        progress = [e for e in events if e.get("type") == "progress"]
        assert progress[-1]["vram"]["available"] is True
        print(
            f"\n[vram] peak {result['vram']['peak_reserved'] / vram.GB:.2f} GB, "
            f"card at {result['vram']['percent']:.0f}%"
        )
    finally:
        settings.update(
            {"performance.vram_warn_percent": original}, persist=False
        )


def test_the_tiled_vae_fallback_decodes_a_large_latent(base):
    import torch

    latent = torch.zeros(1, 4, 256, 256)  # 2048x2048
    decoded = base.vae.decode_tiled(latent, tile_x=64, tile_y=64, overlap=16)
    assert decoded.shape[1] == 2048 and decoded.shape[2] == 2048


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def test_the_png_carries_its_infotext(base):
    from PIL import Image

    result = run({"save": True, "seed": 4321, "checkpoint": base.name})
    path = result["images"][0]["path"]
    with Image.open(path) as image:
        stored = image.info.get("parameters")
    assert stored == result["infotexts"][0]
    assert "Steps: 4" in stored and "Seed: 4321" in stored


def test_the_file_is_named_the_a1111_way(base):
    result = run({"save": True, "seed": 31337, "checkpoint": base.name})
    name = Path(result["images"][0]["path"]).name
    assert name.endswith("-31337.png")
    assert name[:5].isdigit()


def test_the_infotext_round_trips_through_the_parser(base):
    from lunar.engine import infotext

    result = run({"seed": 11, "steps": 5, "cfg_scale": 6.0, "checkpoint": base.name})
    parsed = infotext.parse(result["infotexts"][0])
    assert parsed["seed"] == 11
    assert parsed["steps"] == 5
    assert parsed["cfg_scale"] == 6.0
    assert parsed["width"] == 1024
