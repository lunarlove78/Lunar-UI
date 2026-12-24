"""Sampler / scheduler names map both ways, and Align Your Steps is ours."""

import math

import pytest

from lunar.engine import samplers


# ---------------------------------------------------------------------------
# comfy id -> A1111 display name
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "internal, display",
    [
        ("euler", "Euler"),
        ("euler_ancestral", "Euler a"),
        ("euler_cfg_pp", "Euler CFG++"),
        ("dpmpp_2m", "DPM++ 2M"),
        ("dpmpp_2m_sde_gpu", "DPM++ 2M SDE GPU"),
        ("dpmpp_3m_sde", "DPM++ 3M SDE"),
        ("res_multistep", "Res Multistep"),
        ("uni_pc_bh2", "UniPC BH2"),
        ("ddim", "DDIM"),
        ("lcm", "LCM"),
    ],
)
def test_sampler_display_names(internal, display):
    assert samplers.sampler_display_name(internal) == display


@pytest.mark.parametrize(
    "internal, display",
    [
        ("karras", "Karras"),
        ("exponential", "Exponential"),
        ("sgm_uniform", "SGM Uniform"),
        ("kl_optimal", "KL Optimal"),
        ("beta", "Beta"),
        ("align_your_steps", "Align Your Steps"),
    ],
)
def test_scheduler_display_names(internal, display):
    assert samplers.scheduler_display_name(internal) == display


# ---------------------------------------------------------------------------
# display name (or alias) -> comfy id
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "written, internal",
    [
        ("DPM++ 2M", "dpmpp_2m"),
        ("dpmpp_2m", "dpmpp_2m"),
        ("Euler a", "euler_ancestral"),
        ("euler a", "euler_ancestral"),
        ("Euler CFG++", "euler_cfg_pp"),
        ("UniPC", "uni_pc"),
        ("PLMS", "ddim"),
        ("Res Multistep CFG++", "res_multistep_cfg_pp"),
    ],
)
def test_resolve_sampler(written, internal):
    assert samplers.resolve_sampler(written) == internal


@pytest.mark.parametrize(
    "written, internal",
    [
        ("Karras", "karras"),
        ("SGM Uniform", "sgm_uniform"),
        ("Automatic", "normal"),
        ("Align Your Steps", "align_your_steps"),
        ("AYS", "align_your_steps"),
        ("Polyexponential", "exponential"),
    ],
)
def test_resolve_scheduler(written, internal):
    assert samplers.resolve_scheduler(written) == internal


def test_round_trip_for_every_named_sampler():
    for internal in samplers.SAMPLER_DISPLAY:
        display = samplers.sampler_display_name(internal)
        assert samplers.resolve_sampler(display) == internal, display


def test_round_trip_for_every_named_scheduler():
    for internal in samplers.SCHEDULER_DISPLAY:
        display = samplers.scheduler_display_name(internal)
        assert samplers.resolve_scheduler(display) == internal, display


def test_unknown_names_fall_back_instead_of_raising():
    assert samplers.resolve_sampler("Nonesuch Sampler") == "euler"
    assert samplers.resolve_sampler("Nonesuch", default=None) is None


# ---------------------------------------------------------------------------
# A1111 < 1.7 folded the schedule into the sampler name
# ---------------------------------------------------------------------------
def test_embedded_schedule_is_split_off():
    assert samplers.split_embedded_schedule("DPM++ 2M Karras") == (
        "DPM++ 2M",
        "karras",
    )


def test_embedded_schedule_still_resolves_the_sampler():
    assert samplers.resolve_sampler("DPM++ 2M Karras") == "dpmpp_2m"


def test_a_name_without_a_schedule_is_left_alone():
    assert samplers.split_embedded_schedule("Euler a") == ("Euler a", None)


# ---------------------------------------------------------------------------
# Align Your Steps
# ---------------------------------------------------------------------------
def test_ays_table_is_the_published_one():
    table = samplers.AYS_NOISE_LEVELS["SDXL"]
    assert len(table) == 11
    assert table[0] == pytest.approx(14.6146412293)
    assert table[-1] == pytest.approx(0.0291671582)


def test_ays_interpolation_keeps_the_endpoints():
    out = samplers.loglinear_interp(samplers.AYS_NOISE_LEVELS["SDXL"], 21)
    assert len(out) == 21
    assert out[0] == pytest.approx(14.6146412293, rel=1e-6)
    assert out[-1] == pytest.approx(0.0291671582, rel=1e-6)


def test_ays_interpolation_is_monotonically_decreasing():
    out = samplers.loglinear_interp(samplers.AYS_NOISE_LEVELS["SDXL"], 31)
    assert all(a > b for a, b in zip(out, out[1:]))


def test_ays_at_the_native_step_count_is_the_table_itself():
    out = samplers.loglinear_interp(samplers.AYS_NOISE_LEVELS["SDXL"], 11)
    assert out == pytest.approx(samplers.AYS_NOISE_LEVELS["SDXL"])


def test_ays_is_log_linear_between_table_points():
    table = [8.0, 4.0, 2.0]
    out = samplers.loglinear_interp(table, 5)
    # midpoints of a geometric series are geometric means
    assert out[1] == pytest.approx(math.sqrt(8.0 * 4.0))
    assert out[3] == pytest.approx(math.sqrt(4.0 * 2.0))


def test_ays_registers_itself_in_the_plugin_registry():
    from lunar.plugins.registry import registry

    samplers.register_builtin_schedulers()
    assert registry.get("schedulers", "align_your_steps") is not None


def test_cfgpp_samplers_are_flagged():
    assert samplers.is_cfgpp("euler_cfg_pp")
    assert samplers.is_cfgpp("DPM++ 2M CFG++")
    assert not samplers.is_cfgpp("euler")
