"""The VRAM guard: thresholds, warning events and the pre-flight estimate.

All CPU-only -- the numbers are injected rather than measured, so the logic is
tested without touching the card. The cap itself needs a GPU and is covered in
``test_engine_gpu.py``.
"""

import pytest

from lunar.engine import vram


def usage(percent=50.0, percent_of_cap=None, total_gb=32.0, free_gb=16.0):
    total = int(total_gb * vram.GB)
    free = int(free_gb * vram.GB)
    return {
        "available": True,
        "percent": percent,
        "percent_of_cap": percent if percent_of_cap is None else percent_of_cap,
        "total": total,
        "free": free,
        "used": total - free,
        "reserved": total - free,
        "cap": total,
        "peak_reserved": total - free,
    }


# ---------------------------------------------------------------------------
# threshold
# ---------------------------------------------------------------------------
def test_below_the_threshold_is_not_a_warning():
    assert vram.over_threshold(usage(percent=60.0), threshold=90.0) is False


def test_at_the_threshold_is_a_warning():
    assert vram.over_threshold(usage(percent=90.0), threshold=90.0) is True


def test_above_the_threshold_is_a_warning():
    assert vram.over_threshold(usage(percent=97.0), threshold=90.0) is True


def test_zero_threshold_disables_warnings_entirely():
    assert vram.over_threshold(usage(percent=99.9), threshold=0.0) is False


def test_a_card_without_cuda_never_warns():
    assert vram.over_threshold({"available": False}, threshold=1.0) is False


def test_the_cap_percentage_can_trip_the_warning_on_its_own():
    # plenty of the card free, but the worker is at its own ceiling
    high = usage(percent=30.0, percent_of_cap=95.0)
    assert vram.over_threshold(high, threshold=90.0) is True


# ---------------------------------------------------------------------------
# VramWatch
# ---------------------------------------------------------------------------
@pytest.fixture
def at(monkeypatch):
    """Pin what snapshot() reports, so the watch can be driven directly."""

    def setter(percent):
        monkeypatch.setattr(vram, "snapshot", lambda: usage(percent=percent))

    return setter


def test_no_event_while_usage_is_low(at):
    at(40.0)
    events = []
    watch = vram.VramWatch(events.append, "job-1")
    watch.threshold = 90.0
    assert watch.check() is None
    assert events == []


def test_one_event_once_usage_is_high(at):
    at(95.0)
    events = []
    watch = vram.VramWatch(events.append, "job-1")
    watch.threshold = 90.0
    assert watch.check() is not None
    assert len(events) == 1
    assert events[0]["type"] == "vram_warning"
    assert events[0]["job_id"] == "job-1"
    assert events[0]["level"] == "high"


def test_the_warning_is_not_repeated_for_the_same_job(at):
    at(95.0)
    events = []
    watch = vram.VramWatch(events.append, "job-1")
    watch.threshold = 90.0
    for _ in range(10):
        watch.check()
    assert len(events) == 1, "one warning per job, not one per step"


def test_the_message_names_the_actual_numbers(at):
    at(95.0)
    events = []
    watch = vram.VramWatch(events.append, "j")
    watch.threshold = 90.0
    watch.check()
    message = events[0]["message"]
    assert "95%" in message
    assert "32.0 GB" in message


def test_a_watch_without_a_sink_still_reports(at):
    at(95.0)
    watch = vram.VramWatch(None, "j")
    watch.threshold = 90.0
    assert watch.check() is not None


# ---------------------------------------------------------------------------
# estimate
# ---------------------------------------------------------------------------
def test_the_estimate_grows_with_resolution():
    small = vram.estimate_job(512, 512)
    large = vram.estimate_job(1024, 1024)
    assert large > small


def test_the_estimate_grows_with_batch_size():
    assert vram.estimate_job(1024, 1024, batch_size=4) > vram.estimate_job(
        1024, 1024, batch_size=1
    )


def test_the_estimate_uses_the_final_hires_resolution():
    plain = vram.estimate_job(1024, 1024, hires_scale=1.0)
    upscaled = vram.estimate_job(1024, 1024, hires_scale=2.0)
    assert upscaled > plain


def test_a_hires_scale_below_one_does_not_shrink_the_estimate():
    assert vram.estimate_job(1024, 1024, hires_scale=0.5) == vram.estimate_job(
        1024, 1024, hires_scale=1.0
    )


def test_the_estimate_includes_the_model_weights():
    with_weights = vram.estimate_job(64, 64, include_weights=True)
    without = vram.estimate_job(64, 64, include_weights=False)
    assert with_weights - without == vram.BASE_MODEL_BYTES


# ---------------------------------------------------------------------------
# pre-flight
# ---------------------------------------------------------------------------
def test_no_preflight_warning_when_it_comfortably_fits(monkeypatch):
    monkeypatch.setattr(vram, "snapshot", lambda: usage(free_gb=28.0))
    events = []
    assert vram.preflight(1024, 1024, 1, 1.0, emit=events.append) is None
    assert events == []


def test_a_preflight_warning_when_it_clearly_will_not(monkeypatch):
    monkeypatch.setattr(
        vram, "snapshot", lambda: usage(total_gb=8.0, free_gb=1.0)
    )
    events = []
    event = vram.preflight(2048, 2048, 8, 2.0, emit=events.append, job_id="j")
    assert event is not None
    assert event["level"] == "preflight"
    assert events[0]["job_id"] == "j"
    assert event["estimated"] > event["available"]


def test_the_preflight_message_says_the_job_still_runs(monkeypatch):
    monkeypatch.setattr(vram, "snapshot", lambda: usage(total_gb=8.0, free_gb=0.5))
    event = vram.preflight(2048, 2048, 8, 2.0)
    assert "still run" in event["message"]


def test_preflight_counts_memory_the_worker_can_free(monkeypatch):
    """Already-reserved VRAM is ours to reuse, so it counts as headroom."""
    state = usage(total_gb=32.0, free_gb=2.0)
    state["reserved"] = int(20 * vram.GB)
    monkeypatch.setattr(vram, "snapshot", lambda: state)
    assert vram.preflight(1024, 1024, 1, 1.0) is None


def test_preflight_is_silent_without_a_gpu(monkeypatch):
    monkeypatch.setattr(vram, "snapshot", lambda: {"available": False})
    assert vram.preflight(4096, 4096, 16, 4.0) is None


def test_a_cap_narrows_the_headroom(monkeypatch):
    """With a small cap, a job that would fit on the card still warns."""
    capped = usage(total_gb=32.0, free_gb=28.0)
    capped["cap"] = int(6 * vram.GB)
    monkeypatch.setattr(vram, "snapshot", lambda: capped)
    event = vram.preflight(1024, 1024, 2, 2.0)
    assert event is not None
    assert "under the current cap" in event["message"]


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
def test_the_shipped_default_is_no_cap_and_a_ninety_percent_warning():
    from lunar.core.settings import Settings
    from lunar.core import paths

    shipped = Settings(defaults_file=paths.DEFAULTS_FILE, user_file=paths.TMP_DIR / "nope.yaml")
    assert shipped.get_float("performance.max_vram_gb", -1) == 0
    assert shipped.get_float("performance.vram_warn_percent", -1) == 90


def test_the_warn_threshold_is_read_from_settings(monkeypatch):
    from lunar.core import settings as settings_module

    class Fake:
        def get_float(self, key, default=0.0):
            return 55.0 if key == "performance.vram_warn_percent" else default

    monkeypatch.setattr(settings_module, "get_settings", lambda: Fake())
    monkeypatch.setattr(vram, "get_settings", lambda: Fake())
    assert vram.warn_threshold() == 55.0


# ---------------------------------------------------------------------------
# the tiled-VAE decision
# ---------------------------------------------------------------------------
class FakeVae:
    """Just the two attributes ``vae_memory_required`` reads."""

    vae_dtype = "fp16"

    def __init__(self, per_latent_pixel=1024 * 1024):
        self.per_latent_pixel = per_latent_pixel

    def memory_used_decode(self, shape, dtype):
        return shape[2] * shape[3] * self.per_latent_pixel

    def memory_used_encode(self, shape, dtype):
        return shape[2] * shape[3] * self.per_latent_pixel


@pytest.fixture
def vae_settings(monkeypatch):
    """Drive the threshold and the free-memory reading from the test."""
    values = {"performance.tiled_vae_threshold_px": 1536 * 1536}
    free = {"bytes": 20 * vram.GB}

    class Fake:
        def get_int(self, key, default=0):
            return int(values.get(key, default))

        def get_float(self, key, default=0.0):
            return float(values.get(key, default))

        def get_bool(self, key, default=False):
            return bool(values.get(key, default))

    monkeypatch.setattr(vram, "get_settings", lambda: Fake())
    monkeypatch.setattr(vram, "free_vram", lambda: free["bytes"])
    return values, free


def test_a_small_image_decodes_whole(vae_settings):
    tiled, why = vram.should_tile_vae(FakeVae(), (1, 4, 128, 128), "decode", 1024 * 1024)
    assert tiled is False and why == ""


def test_an_image_over_the_threshold_is_tiled(vae_settings):
    tiled, why = vram.should_tile_vae(
        FakeVae(), (1, 4, 225, 225), "decode", 1800 * 1800
    )
    assert tiled is True
    assert "threshold" in why


def test_a_zero_threshold_leaves_only_the_memory_estimate(vae_settings):
    values, _ = vae_settings
    values["performance.tiled_vae_threshold_px"] = 0
    tiled, _ = vram.should_tile_vae(
        FakeVae(per_latent_pixel=1), (1, 4, 225, 225), "decode", 1800 * 1800
    )
    assert tiled is False


def test_an_estimate_larger_than_free_memory_is_tiled(vae_settings):
    _, free = vae_settings
    free["bytes"] = 1 * vram.GB
    tiled, why = vram.should_tile_vae(
        FakeVae(), (1, 4, 64, 64), "decode", 512 * 512
    )
    assert tiled is True
    assert "GB free" in why


def test_a_vae_without_an_estimator_is_never_tiled_on_memory(vae_settings):
    class NoEstimator:
        vae_dtype = "fp16"

    tiled, _ = vram.should_tile_vae(NoEstimator(), (1, 4, 64, 64), "decode", 512 * 512)
    assert tiled is False


def test_the_shipped_tiling_defaults_are_sane():
    from lunar.core import paths
    from lunar.core.settings import Settings

    shipped = Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=paths.TMP_DIR / "nope.yaml"
    )
    assert shipped.get_int("performance.tiled_vae_threshold_px", 0) == 1536 * 1536
    assert shipped.get_bool("performance.free_unet_for_vae", False) is True
    assert shipped.get_bool("performance.log_vram_stages", True) is False
    assert shipped.get_float("performance.reserve_vram_gb", 0.0) == 1.5


# ---------------------------------------------------------------------------
# the reserve handed to comfy
# ---------------------------------------------------------------------------
def test_the_reserve_is_the_configured_one_without_a_cap():
    from lunar.engine import comfy_boot

    assert comfy_boot.choose_reserve_vram(32 * vram.GB, 1.5, 0.0) == 1.5


def test_a_cap_raises_the_reserve_to_match_it():
    from lunar.engine import comfy_boot

    # 32 GB card capped at 24 GB: comfy must think 9.5 GB is spoken for.
    assert comfy_boot.choose_reserve_vram(32 * vram.GB, 1.5, 24.0) == 9.5


def test_a_cap_larger_than_the_card_does_not_lower_the_reserve():
    from lunar.engine import comfy_boot

    assert comfy_boot.choose_reserve_vram(16 * vram.GB, 1.5, 64.0) == 1.5


def test_a_negative_reserve_is_clamped():
    from lunar.engine import comfy_boot

    assert comfy_boot.choose_reserve_vram(32 * vram.GB, -3.0, 0.0) == 0.0
