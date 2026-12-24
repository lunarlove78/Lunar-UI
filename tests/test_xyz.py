"""X/Y/Z plot: value syntax, axis rules, cell order and seed handling.

Pure parsing -- no worker, no GPU, no image is ever made here.
"""

import pytest

from lunar.engine import xyz


def parse(axis_id, text, ctx=None):
    return xyz.parse_values(xyz.AXES_BY_ID[axis_id], text, ctx)


# ---------------------------------------------------------------------------
# splitting
# ---------------------------------------------------------------------------
def test_a_plain_list_splits_on_commas():
    assert parse("steps", "10, 20,30") == [10, 20, 30]


def test_whitespace_is_trimmed_and_empties_dropped():
    assert parse("steps", "  10 ,, 20 , ") == [10, 20]


def test_quotes_keep_a_comma_inside_one_value():
    assert parse("prompt_sr", '"a, b", c') == ["a, b", "c"]


def test_an_empty_axis_is_an_error():
    with pytest.raises(xyz.AxisError):
        parse("steps", "   ")


# ---------------------------------------------------------------------------
# ranges
# ---------------------------------------------------------------------------
def test_a_dash_is_an_inclusive_range():
    assert parse("steps", "1-5") == [1, 2, 3, 4, 5]


def test_a_descending_range_counts_down():
    assert parse("steps", "5-1") == [5, 4, 3, 2, 1]


def test_an_explicit_step_is_honoured():
    assert parse("steps", "1-9 (+2)") == [1, 3, 5, 7, 9]


def test_a_negative_step_counts_down():
    assert parse("steps", "9-1 (-4)") == [9, 5, 1]


def test_a_step_that_runs_the_wrong_way_is_an_error():
    with pytest.raises(xyz.AxisError):
        parse("steps", "1-9 (-2)")


def test_a_count_gives_evenly_spaced_values_including_both_ends():
    assert parse("cfg_scale", "1.0-2.0 [5]") == [1.0, 1.25, 1.5, 1.75, 2.0]


def test_a_count_of_one_is_just_the_start():
    assert parse("cfg_scale", "3.0-9.0 [1]") == [3.0]


def test_a_lone_negative_number_is_a_value_not_a_range():
    assert parse("seed", "-1") == [-1]


def test_a_range_may_start_negative():
    assert parse("seed", "-1-1") == [-1, 0, 1]


def test_int_axes_round_their_values():
    assert parse("steps", "1.0-2.0 [3]") == [1, 2, 2]


def test_float_axes_keep_the_fraction():
    assert parse("cfg_scale", "5.5") == [5.5]


def test_junk_is_an_error():
    with pytest.raises(xyz.AxisError):
        parse("steps", "twenty")


def test_values_outside_the_axis_range_are_rejected():
    with pytest.raises(xyz.AxisError):
        parse("steps", "0")
    with pytest.raises(xyz.AxisError):
        parse("clip_skip", "99")


# ---------------------------------------------------------------------------
# enums
# ---------------------------------------------------------------------------
def test_samplers_match_by_id_and_by_label():
    assert parse("sampler", "euler_ancestral, DPM++ 2M") == [
        "euler_ancestral",
        "dpmpp_2m",
    ]


def test_sampler_matching_ignores_case():
    assert parse("sampler", "EULER A") == ["euler_ancestral"]


def test_an_unknown_sampler_is_an_error():
    with pytest.raises(xyz.AxisError):
        parse("sampler", "not_a_sampler")


def test_schedulers_match_by_label():
    assert parse("scheduler", "Karras") == ["karras"]


def test_checkpoints_match_the_supplied_list():
    ctx = {"checkpoints": ["SDXL/base.safetensors", "anime.safetensors"]}
    assert parse("checkpoint", "ANIME.safetensors", ctx) == ["anime.safetensors"]


def test_a_checkpoint_that_is_not_installed_is_an_error():
    with pytest.raises(xyz.AxisError):
        parse("checkpoint", "missing.safetensors", {"checkpoints": ["a.safetensors"]})


def test_without_a_list_an_enum_value_is_taken_on_trust():
    assert parse("checkpoint", "whatever.safetensors", {}) == ["whatever.safetensors"]


def test_vae_accepts_automatic_and_none():
    ctx = {"vaes": ["Automatic", "None", "sdxl-vae.safetensors"]}
    assert parse("vae", "automatic, none", ctx) == ["Automatic", "None"]


def test_upscalers_match_dict_style_options():
    ctx = {"upscalers": [{"id": "Latent", "label": "Latent", "kind": "latent"}]}
    assert parse("hr_upscaler", "latent", ctx) == ["Latent"]


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------
def test_labels_read_like_infotext():
    assert xyz.label(xyz.AXES_BY_ID["cfg_scale"], 5.5) == "CFG scale: 5.5"
    assert xyz.label(xyz.AXES_BY_ID["steps"], 20) == "Steps: 20"
    assert xyz.label(xyz.AXES_BY_ID["sampler"], "euler_ancestral") == "Sampler: Euler a"


def test_whole_floats_lose_their_trailing_zero():
    assert xyz.label(xyz.AXES_BY_ID["cfg_scale"], 7.0) == "CFG scale: 7"


# ---------------------------------------------------------------------------
# plans
# ---------------------------------------------------------------------------
BASE = {"prompt": "a cat", "negative_prompt": "blurry", "seed": 1234, "subseed": 5}


def plan_for(x=None, y=None, z=None, mode="txt2img", request=None, options=None):
    return xyz.build_plan(
        mode,
        dict(request or BASE),
        x,
        y,
        z,
        options,
        rng=lambda: 777,
    )


def test_a_plot_with_no_axes_is_a_single_cell():
    plan = plan_for()
    assert len(plan.cells) == 1
    assert plan.shape == (1, 1, 1)


def test_the_cell_count_is_the_product_of_the_axes():
    plan = plan_for(
        {"type": "steps", "values": "10, 20"},
        {"type": "cfg_scale", "values": "5, 6, 7"},
        {"type": "clip_skip", "values": "1, 2"},
    )
    assert len(plan.cells) == 12
    assert plan.shape == (2, 3, 2)


def test_the_same_axis_may_not_be_used_twice():
    with pytest.raises(xyz.AxisError) as info:
        plan_for(
            {"type": "steps", "values": "10"},
            {"type": "steps", "values": "20"},
        )
    assert info.value.axis == "y"


def test_nothing_may_be_repeated():
    plan = plan_for({"type": "steps", "values": "10, 20"})
    assert plan.y.axis.id == "none" and plan.z.axis.id == "none"


def test_an_axis_the_mode_does_not_have_is_rejected():
    with pytest.raises(xyz.AxisError) as info:
        plan_for({"type": "denoising_strength", "values": "0.5"})
    assert info.value.axis == "x"

    with pytest.raises(xyz.AxisError) as info:
        plan_for(
            {"type": "hr_scale", "values": "1.5"},
            mode="img2img",
            request={**BASE, "init_image": "x"},
        )
    assert info.value.axis == "x"


def test_img2img_accepts_its_own_axis():
    plan = plan_for(
        {"type": "denoising_strength", "values": "0.3, 0.6"},
        mode="img2img",
        request={**BASE, "init_image": "x"},
    )
    assert [c.coords[0] for c in plan.cells] == [0, 1]


def test_the_cap_is_enforced():
    with pytest.raises(xyz.AxisError) as info:
        plan_for(
            {"type": "steps", "values": "1-21"},
            {"type": "cfg_scale", "values": "1-21"},
        )
    assert info.value.axis is None
    assert str(xyz.MAX_CELLS) in str(info.value)


def test_a_plot_exactly_at_the_cap_is_allowed():
    plan = plan_for(
        {"type": "steps", "values": "1-20"},
        {"type": "cfg_scale", "values": "1-20"},
    )
    assert len(plan.cells) == xyz.MAX_CELLS


def test_an_unknown_axis_id_is_an_error():
    with pytest.raises(xyz.AxisError) as info:
        plan_for({"type": "hyperparameters", "values": "1"})
    assert info.value.axis == "x"


# ---------------------------------------------------------------------------
# ordering
# ---------------------------------------------------------------------------
def test_by_default_x_runs_fastest_and_z_slowest():
    plan = plan_for(
        {"type": "steps", "values": "10, 20"},
        {"type": "cfg_scale", "values": "5, 6"},
    )
    assert [cell.coords for cell in plan.cells] == [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
    ]


def test_the_checkpoint_axis_becomes_the_outermost_loop():
    ctx = {"checkpoints": ["a.safetensors", "b.safetensors"]}
    plan = xyz.build_plan(
        "txt2img",
        dict(BASE),
        {"type": "checkpoint", "values": "a.safetensors, b.safetensors"},
        {"type": "steps", "values": "10, 20"},
        ctx=ctx,
    )
    # every cell of checkpoint a, then every cell of checkpoint b
    assert [cell.coords[0] for cell in plan.cells] == [0, 0, 1, 1]
    loads = [plan.apply(cell)["checkpoint"] for cell in plan.cells]
    assert loads == ["a.safetensors"] * 2 + ["b.safetensors"] * 2


def test_a_checkpoint_on_y_is_hoisted_too():
    ctx = {"checkpoints": ["a.safetensors", "b.safetensors"]}
    plan = xyz.build_plan(
        "txt2img",
        dict(BASE),
        {"type": "steps", "values": "10, 20"},
        {"type": "checkpoint", "values": "a.safetensors, b.safetensors"},
        ctx=ctx,
    )
    assert [cell.coords[1] for cell in plan.cells] == [0, 0, 1, 1]


# ---------------------------------------------------------------------------
# applying
# ---------------------------------------------------------------------------
def test_each_cell_gets_its_own_values():
    plan = plan_for(
        {"type": "steps", "values": "10, 20"},
        {"type": "cfg_scale", "values": "5, 6"},
    )
    made = [plan.apply(cell) for cell in plan.cells]
    assert [(p["steps"], p["cfg_scale"]) for p in made] == [
        (10, 5.0),
        (20, 5.0),
        (10, 6.0),
        (20, 6.0),
    ]


def test_the_base_request_is_not_mutated():
    request = dict(BASE)
    plan = xyz.build_plan(
        "txt2img", request, {"type": "steps", "values": "40"}, rng=lambda: 1
    )
    plan.apply(plan.cells[0])
    assert request["prompt"] == "a cat"
    assert "steps" not in request


def test_a_hires_axis_turns_hires_fix_on():
    plan = plan_for({"type": "hr_scale", "values": "1.5, 2.0"})
    params = plan.apply(plan.cells[0])
    assert params["enable_hr"] is True
    assert params["hr_scale"] == 1.5


def test_prompt_sr_replaces_the_search_term_in_both_prompts():
    request = {"prompt": "a cat on a mat", "negative_prompt": "ugly cat", "seed": 1}
    plan = xyz.build_plan(
        "txt2img",
        request,
        {"type": "prompt_sr", "values": "cat, dog, fox"},
        rng=lambda: 1,
    )
    made = [plan.apply(cell) for cell in plan.cells]
    assert [p["prompt"] for p in made] == [
        "a cat on a mat",
        "a dog on a mat",
        "a fox on a mat",
    ]
    assert [p["negative_prompt"] for p in made] == ["ugly cat", "ugly dog", "ugly fox"]


def test_prompt_sr_needs_its_term_to_be_in_the_prompt():
    with pytest.raises(xyz.AxisError) as info:
        xyz.build_plan(
            "txt2img",
            {"prompt": "a cat", "negative_prompt": ""},
            {"type": "prompt_sr", "values": "dog, fox"},
            rng=lambda: 1,
        )
    assert info.value.axis == "x"


def test_prompt_sr_may_match_the_negative_prompt():
    plan = xyz.build_plan(
        "txt2img",
        {"prompt": "a cat", "negative_prompt": "blurry"},
        {"type": "prompt_sr", "values": "blurry, grainy"},
        rng=lambda: 1,
    )
    assert plan.apply(plan.cells[1])["negative_prompt"] == "grainy"


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------
def test_a_random_seed_is_pinned_once_for_the_whole_plot():
    plan = xyz.build_plan(
        "txt2img",
        {"prompt": "x", "seed": -1, "subseed": -1},
        {"type": "steps", "values": "10, 20"},
        rng=lambda: 4242,
    )
    seeds = {plan.apply(cell)["seed"] for cell in plan.cells}
    assert seeds == {4242}
    assert plan.request["subseed"] == 4242


def test_keep_random_seeds_leaves_minus_one_alone():
    plan = xyz.build_plan(
        "txt2img",
        {"prompt": "x", "seed": -1},
        {"type": "steps", "values": "10, 20"},
        options={"keep_random_seeds": True},
        rng=lambda: 4242,
    )
    assert {plan.apply(cell)["seed"] for cell in plan.cells} == {-1}


def test_a_seed_axis_of_minus_one_stays_random_per_cell():
    plan = xyz.build_plan(
        "txt2img",
        {"prompt": "x", "seed": -1},
        {"type": "seed", "values": "-1, 5"},
        rng=lambda: 4242,
    )
    assert [plan.apply(cell)["seed"] for cell in plan.cells] == [-1, 5]


def test_an_explicit_seed_is_left_as_it_is():
    plan = plan_for({"type": "steps", "values": "10"})
    assert plan.apply(plan.cells[0])["seed"] == 1234


# ---------------------------------------------------------------------------
# infotext
# ---------------------------------------------------------------------------
def test_the_script_suffix_names_every_axis_in_use():
    plan = plan_for(
        {"type": "steps", "values": "10, 20"},
        {"type": "cfg_scale", "values": "5, 6"},
    )
    suffix = plan.script_suffix()
    assert suffix == (
        'Script: X/Y/Z plot, X Type: Steps, X Values: "10, 20", X Type Id: steps, '
        'Y Type: CFG scale, Y Values: "5, 6", Y Type Id: cfg_scale'
    )


def test_the_script_suffix_round_trips_through_the_infotext_parser():
    from lunar.engine import infotext

    plan = plan_for({"type": "prompt_sr", "values": 'cat, "a, ""b""", c\\d'})
    line = "Steps: 20, Seed: 1, Sampler: Euler, " + plan.script_suffix()
    extra = infotext.parse(line)["extra"]
    assert extra["Script"] == "X/Y/Z plot"
    assert extra["X Type Id"] == "prompt_sr"
    assert extra["X Values"] == plan.x.text


def test_an_unused_axis_is_left_out_of_the_suffix():
    plan = plan_for({"type": "steps", "values": "10"})
    assert "Y Type" not in plan.script_suffix()


def test_options_default_the_way_the_ui_does():
    assert xyz.normalise_options(None) == {
        "draw_legend": True,
        "keep_random_seeds": False,
        "save_cells": True,
        "include_subgrids": False,
    }


def test_the_axis_listing_is_filtered_by_mode():
    txt = {item["id"] for item in xyz.axis_listing("txt2img")}
    img = {item["id"] for item in xyz.axis_listing("img2img")}
    assert "hr_scale" in txt and "hr_scale" not in img
    assert "denoising_strength" in img and "denoising_strength" not in txt
    assert "none" in txt and "none" in img


# ---------------------------------------------------------------------------
# LoRA weight
# ---------------------------------------------------------------------------
LORA_BASE = {
    "prompt": "a cat <lora:style one:0.8>",
    "negative_prompt": "blurry",
    "seed": 1234,
    "subseed": 5,
}


def lora_plan(x=None, y=None, z=None, request=None, mode="txt2img"):
    return plan_for(x, y, z, mode=mode, request=dict(request or LORA_BASE))


SR = {"type": "prompt_sr", "values": "<lora:style one:0.8>, <lora:style two:0.8>"}
WEIGHT = {"type": "lora_weight", "values": "0.4, 0.7"}


def test_lora_weight_is_a_float_axis_in_both_modes():
    axis = xyz.AXES_BY_ID["lora_weight"]
    assert axis.kind == "float"
    assert axis.label == "LoRA weight"
    assert set(axis.modes) == {"txt2img", "img2img"}
    txt = {item["id"] for item in xyz.axis_listing("txt2img")}
    img = {item["id"] for item in xyz.axis_listing("img2img")}
    assert "lora_weight" in txt and "lora_weight" in img


def test_lora_weight_values_parse_as_floats_and_ranges():
    assert parse("lora_weight", "0.4, 0.7") == [0.4, 0.7]
    assert parse("lora_weight", "0.0-1.0 [3]") == [0.0, 0.5, 1.0]


def test_lora_weight_labels_read_like_the_other_float_axes():
    assert xyz.label(xyz.AXES_BY_ID["lora_weight"], 0.7) == "LoRA weight: 0.7"


def test_lora_weight_is_in_the_script_suffix():
    plan = lora_plan(SR, WEIGHT)
    suffix = plan.script_suffix()
    assert "Y Type: LoRA weight" in suffix
    assert 'Y Values: "0.4, 0.7"' in suffix


def test_lora_names_are_collected_from_every_search_and_replace_value():
    plan = lora_plan(SR, WEIGHT)
    assert plan.y.lora_names == ("style one", "style two")


def test_a_single_weight_is_rewritten():
    plan = lora_plan(SR, WEIGHT)
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:style one:0.4>"


def test_a_bare_tag_gains_the_weight():
    plan = lora_plan(
        {"type": "prompt_sr", "values": "<lora:style one>, <lora:style two>"},
        WEIGHT,
        request=dict(LORA_BASE, prompt="a cat <lora:style one>"),
    )
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:style one:0.4>"


def test_a_double_weight_keeps_both_parts():
    plan = lora_plan(
        {
            "type": "prompt_sr",
            "values": "<lora:style one:0.8:0.2>, <lora:style two:0.8:0.2>",
        },
        WEIGHT,
        request=dict(LORA_BASE, prompt="a cat <lora:style one:0.8:0.2>"),
    )
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:style one:0.4:0.4>"


def test_a_lora_the_search_and_replace_never_mentions_is_untouched():
    plan = lora_plan(
        SR,
        WEIGHT,
        request=dict(LORA_BASE, prompt="a cat <lora:style one:0.8> <lora:other:0.3>"),
    )
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:style one:0.4> <lora:other:0.3>"


def test_the_negative_prompt_is_rewritten_too():
    plan = lora_plan(
        SR,
        WEIGHT,
        request=dict(LORA_BASE, negative_prompt="blurry <lora:style one:0.9>"),
    )
    params = plan.apply(plan.cells[0])
    assert params["negative_prompt"] == "blurry <lora:style one:0.4>"


def test_search_and_replace_runs_before_the_weight_whatever_the_slot():
    # S/R on Y, weight on X: the substituted lora still gets the weight.
    plan = lora_plan(WEIGHT, SR)
    cell = next(c for c in plan.cells if c.coords[:2] == (1, 1))
    params = plan.apply(cell)
    assert params["prompt"] == "a cat <lora:style two:0.7>"


def test_search_and_replace_first_then_the_weight_on_z():
    plan = lora_plan({"type": "steps", "values": "10"}, WEIGHT, SR)
    cell = next(c for c in plan.cells if c.coords == (0, 1, 1))
    params = plan.apply(cell)
    assert params["prompt"] == "a cat <lora:style two:0.7>"


def test_lyco_tags_are_rewritten_with_their_own_keyword():
    plan = lora_plan(
        {"type": "prompt_sr", "values": "<lyco:style one:0.8>, <lyco:style two:0.8>"},
        WEIGHT,
        request=dict(LORA_BASE, prompt="a cat <lyco:style one:0.8>"),
    )
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lyco:style one:0.4>"


def test_a_whole_weight_loses_its_trailing_zeros():
    plan = lora_plan(SR, {"type": "lora_weight", "values": "1.0"})
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:style one:1>"


def test_lora_weight_with_no_axis_and_no_lora_in_the_prompt_is_an_error():
    with pytest.raises(xyz.AxisError) as excinfo:
        lora_plan(WEIGHT, request=dict(BASE))
    assert str(excinfo.value) == xyz.LORA_WEIGHT_ERROR
    assert excinfo.value.axis == "x"


def test_lora_weight_no_longer_falls_back_to_the_tab_lora():
    # the one LoRA in the base prompt is the LoRA tab's: LoRA weight (tab) owns it
    with pytest.raises(xyz.AxisError) as excinfo:
        lora_plan(WEIGHT)  # LORA_BASE carries <lora:style one:0.8>
    assert str(excinfo.value) == xyz.LORA_WEIGHT_ERROR
    assert "LoRA weight (tab)" in xyz.LORA_WEIGHT_ERROR


TAB_WEIGHT = {"type": "lora_weight_tab", "values": "0.4, 0.7"}


def test_lora_weight_tab_is_a_float_axis_in_both_modes():
    axis = xyz.AXES_BY_ID["lora_weight_tab"]
    assert axis.kind == "float"
    assert axis.label == "LoRA weight (tab)"
    assert set(axis.modes) == {"txt2img", "img2img"}


def test_lora_weight_tab_sets_the_one_tab_lora():
    plan = lora_plan(TAB_WEIGHT)
    params = plan.apply(plan.cells[1])
    assert params["prompt"] == "a cat <lora:style one:0.7>"


def test_lora_weight_tab_sets_every_tab_lora():
    request = dict(BASE, prompt="a cat <lora:one:0.8> <lora:two:0.5>")
    plan = lora_plan(TAB_WEIGHT, request=request)
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:one:0.4> <lora:two:0.4>"


def test_the_one_lora_may_be_in_the_negative_prompt_and_repeated():
    request = dict(
        BASE,
        prompt="a cat <lora:One:0.8>",
        negative_prompt="<lora:one.safetensors:0.3>",
    )
    plan = lora_plan(TAB_WEIGHT, request=request)
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:One:0.4>"
    assert params["negative_prompt"] == "<lora:one.safetensors:0.4>"


def test_lora_weight_tab_with_no_tab_lora_is_an_error():
    with pytest.raises(xyz.AxisError) as excinfo:
        lora_plan(TAB_WEIGHT, request=dict(BASE))
    assert str(excinfo.value) == xyz.LORA_WEIGHT_TAB_ERROR
    assert excinfo.value.axis == "x"


def test_lora_weight_tab_skips_a_lora_the_plot_names():
    # tab has one + two; the LoRA axis names two, so the tab axis only moves one
    request = dict(BASE, prompt="a cat <lora:one:0.8> <lora:two:0.5>")
    axis = {"type": "lora", "values": "two"}
    plan = plan_for(axis, TAB_WEIGHT, request=request)
    params = plan.apply(next(c for c in plan.cells if c.coords[:2] == (0, 0)))
    assert params["prompt"] == "a cat <lora:one:0.4> <lora:two:0.5>"


def test_lora_weight_tab_with_only_plot_loras_in_the_tab_is_an_error():
    plan_sr = {"type": "prompt_sr", "values": "<lora:style one:0.8>, <lora:style two:0.8>"}
    with pytest.raises(xyz.AxisError) as excinfo:
        lora_plan(plan_sr, TAB_WEIGHT)
    assert str(excinfo.value) == xyz.LORA_WEIGHT_TAB_ERROR


def test_both_weight_axes_vary_plot_and_tab_loras_separately():
    request = dict(BASE, prompt="a cat <lora:tab:0.8>")
    axis = {"type": "lora", "values": "plotted"}
    plan = plan_for(
        axis,
        {"type": "lora_weight", "values": "0.2, 0.3"},
        {"type": "lora_weight_tab", "values": "0.5, 0.6"},
        request=request,
    )
    params = plan.apply(next(c for c in plan.cells if c.coords == (0, 1, 1)))
    assert params["prompt"] == "a cat <lora:tab:0.6> <lora:plotted:0.3>"


def test_lora_weight_with_a_prompt_sr_axis_that_has_no_lora_tags_is_an_error():
    with pytest.raises(xyz.AxisError) as excinfo:
        lora_plan({"type": "prompt_sr", "values": "cat, dog"}, WEIGHT, request=dict(BASE))
    assert str(excinfo.value) == xyz.LORA_WEIGHT_ERROR
    assert excinfo.value.axis == "y"


def test_set_lora_weights_leaves_text_alone_when_no_names_are_given():
    text = "a cat <lora:style one:0.8>"
    assert xyz.set_lora_weights(text, (), 0.4) == text


def test_lora_names_ignores_anything_that_is_not_a_tag():
    assert xyz.lora_names("a cat, <lora:style one:0.8>, (cat:1.2)") == ["style one"]


def test_one_lora_written_four_ways_is_one_name():
    text = "<lora:foo:0.8> <lora:FOO:0.8> <lora:foo.safetensors:0.8> <lora:style/foo:0.8>"
    assert xyz.lora_names(text) == ["foo"]


def test_a_path_or_extension_in_the_axis_still_matches_a_bare_tag():
    text = "a cat <lora:foo:0.8> and <lora:other:0.3>"
    assert xyz.set_lora_weights(text, ["style/foo.safetensors"], 0.4) == (
        "a cat <lora:foo:0.4> and <lora:other:0.3>"
    )


def test_a_rewritten_tag_keeps_the_name_exactly_as_it_was_written():
    text = "a cat <lora:Style/Foo.safetensors:0.8>"
    assert xyz.set_lora_weights(text, ["foo"], 0.4) == "a cat <lora:Style/Foo.safetensors:0.4>"


def test_a_name_that_is_only_an_extension_is_left_whole():
    # ".safetensors" is a strange name, but stripping it would leave nothing
    # and make every such tag the same key.
    assert xyz.lora_names("<lora:.safetensors:0.5>") == [".safetensors"]


# ---------------------------------------------------------------------------
# the LoRA axis
# ---------------------------------------------------------------------------
LORA_CTX = {"loras": ["style/one.safetensors", "two.safetensors"]}

LORA_AXIS = {"type": "lora", "values": "one, two, None"}


def test_the_lora_axis_is_an_enum_axis_in_both_modes():
    axis = xyz.AXES_BY_ID["lora"]
    assert axis.kind == "enum"
    assert axis.label == "LoRA"
    assert axis.field == ""
    assert set(axis.modes) == {"txt2img", "img2img"}
    txt = {item["id"] for item in xyz.axis_listing("txt2img")}
    img = {item["id"] for item in xyz.axis_listing("img2img")}
    assert "lora" in txt and "lora" in img


def test_a_lora_axis_resolves_stems_and_paths_against_the_context():
    assert parse("lora", "one, TWO.safetensors", LORA_CTX) == [
        "style/one.safetensors",
        "two.safetensors",
    ]


def test_none_is_a_value_of_its_own_whatever_its_case():
    assert parse("lora", "none, one", LORA_CTX) == ["None", "style/one.safetensors"]


def test_a_lora_that_is_not_installed_is_refused():
    with pytest.raises(xyz.AxisError):
        parse("lora", "missing", LORA_CTX)


def test_a_lora_is_taken_on_trust_when_there_is_no_list():
    assert parse("lora", "one") == ["one"]


def test_a_lora_axis_labels_by_stem():
    axis = xyz.AXES_BY_ID["lora"]
    assert xyz.label(axis, "style/one.safetensors") == "LoRA: one"
    assert xyz.label(axis, "None") == "LoRA: None"


def test_a_lora_cell_replaces_the_axis_tags_in_the_base_prompt():
    plan = lora_plan(LORA_AXIS, request=dict(LORA_BASE, prompt="a cat <lora:one:0.6>"))
    first = plan.apply(plan.cells[0])
    assert first["prompt"] == "a cat <lora:one:0.6>"
    # the weight travels with the file it was written for, so the next cell
    # starts its own LoRA at 1 rather than inheriting a number meant for one
    second = plan.apply(next(c for c in plan.cells if c.coords[0] == 1))
    assert second["prompt"] == "a cat <lora:two:1>"


def test_the_none_cell_carries_no_tag_at_all():
    plan = lora_plan(LORA_AXIS, request=dict(LORA_BASE, prompt="a cat <lora:one:0.6>"))
    params = plan.apply(next(c for c in plan.cells if c.coords[0] == 2))
    assert params["prompt"] == "a cat"


def test_a_lora_the_axis_never_names_stays_where_it_is():
    plan = lora_plan(
        LORA_AXIS,
        request=dict(LORA_BASE, prompt="a cat <lora:one:0.6> <lora:other:0.3>"),
    )
    params = plan.apply(next(c for c in plan.cells if c.coords[0] == 1))
    assert params["prompt"] == "a cat <lora:other:0.3> <lora:two:1>"


def test_a_lora_cell_weighs_1_when_the_request_had_none_of_them():
    plan = lora_plan(LORA_AXIS, request=dict(BASE))
    params = plan.apply(plan.cells[0])
    assert params["prompt"] == "a cat <lora:one:1>"


def test_the_weight_axis_binds_to_the_lora_axis():
    plan = lora_plan(LORA_AXIS, WEIGHT, request=dict(BASE))
    assert plan.x.lora_names == ()
    assert plan.y.lora_names == ("one", "two")
    params = plan.apply(next(c for c in plan.cells if c.coords[:2] == (1, 1)))
    assert params["prompt"] == "a cat <lora:two:0.7>"


def test_the_none_cell_is_left_alone_by_the_weight_axis():
    plan = lora_plan(LORA_AXIS, WEIGHT, request=dict(BASE))
    params = plan.apply(next(c for c in plan.cells if c.coords[:2] == (2, 1)))
    assert params["prompt"] == "a cat"


def test_lora_weight_is_only_an_error_when_neither_axis_is_there():
    # a LoRA axis is reason enough for it, with no Prompt S/R anywhere
    assert xyz.build_plan("txt2img", dict(BASE), LORA_AXIS, WEIGHT) is not None
    with pytest.raises(xyz.AxisError) as excinfo:
        lora_plan(WEIGHT, request=dict(BASE))
    assert str(excinfo.value) == xyz.LORA_WEIGHT_ERROR
    assert "LoRA axis" in xyz.LORA_WEIGHT_ERROR


def test_strip_loras_hands_back_what_the_tags_weighed():
    text, weights = xyz.strip_loras("a cat <lora:one:0.6> <lora:two>", ["one", "two"])
    assert text == "a cat"
    assert weights == {"one": ":0.6", "two": ":1"}


@pytest.mark.parametrize("weight", [0, -0.35, 1, 2.5])
def test_lora_axis_weight_sets_every_selected_lora(weight):
    plan = xyz.build_plan(
        "txt2img", dict(BASE, prompt="a cat <lora:one:0.6:0.2>"),
        x=LORA_AXIS, options={"lora_axis_weight": weight},
    )
    for index, name in enumerate(("one", "two")):
        prompt = plan.apply(plan.cells[index])["prompt"]
        assert f"<lora:{name}:{xyz._format_weight(weight)}>" in prompt
        assert ":0.6" not in prompt
    assert "<lora:" not in plan.apply(plan.cells[2])["prompt"]


def test_lora_weight_axis_overrides_the_axis_weight_regardless_of_axis_order():
    plan = xyz.build_plan(
        "txt2img", dict(BASE), x=WEIGHT, z=LORA_AXIS,
        options={"lora_axis_weight": 0.35},
    )
    assert "<lora:one:0.4>" in plan.apply(plan.cells[0])["prompt"]


def test_lora_axis_weight_suffix_round_trips_through_infotext():
    from lunar.engine.infotext import parse

    plan = xyz.build_plan("txt2img", dict(BASE), x=LORA_AXIS, options={"lora_axis_weight": -0.35})
    suffix = plan.script_suffix()
    assert "LoRA axis weight: -0.35" in suffix
    parsed = parse("a cat\nSteps: 20, Seed: 1, Sampler: Euler, " + suffix)
    assert str(parsed["extra"]["LoRA axis weight"]) == "-0.35"


@pytest.mark.parametrize("options", [{}, {"lora_axis_weight": None}, {"lora_axis_weight": 1}])
def test_default_lora_axis_weight_has_no_suffix(options):
    plan = xyz.build_plan("txt2img", dict(BASE), x=LORA_AXIS, options=options)
    assert "LoRA axis weight:" not in plan.script_suffix()


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -6, 6, "0.5", True])
def test_invalid_lora_axis_weight_is_refused(weight):
    with pytest.raises(xyz.AxisError, match="LoRA axis weight"):
        xyz.build_plan("txt2img", dict(BASE), x=LORA_AXIS, options={"lora_axis_weight": weight})
