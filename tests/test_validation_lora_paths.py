"""Full-path LoRAs on the LoRA axis, LoRA-major order and the new options.

Pure plan building: tmp folders stand in for the scanned folder and the
configured LoRA folder (passed as ``ctx["lora_roots"]``), so neither
models/ nor config/user.yaml is read.
"""

from pathlib import Path

import pytest

from lunar.engine import xyz


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"lora")
    return path


@pytest.fixture
def folders(tmp_path):
    scanned = tmp_path / "scanned"
    configured = tmp_path / "configured"
    outside = tmp_path / "outside"
    for folder in (scanned, configured, outside):
        folder.mkdir()
    return scanned, configured, outside


def plan_for(values, folders, options=None, y=None, request=None):
    scanned, configured, _ = folders
    chosen = {"lora_folder": str(scanned)}
    chosen.update(options or {})
    return xyz.build_plan(
        "txt2img",
        request or {"prompt": "a cat", "seed": 1},
        {"type": "lora", "values": values},
        y,
        None,
        chosen,
        ctx={"lora_roots": [str(configured)], "loras": ["listed.safetensors"]},
    )


def quoted(*paths):
    return ", ".join(f'"{p}"' for p in paths)


# ---------------------------------------------------------------------------
# containment
# ---------------------------------------------------------------------------
def test_a_path_inside_the_scanned_folder_is_accepted(folders):
    lora = touch(folders[0] / "sub" / "epoch10.safetensors")
    plan = plan_for(quoted(lora), folders)
    assert plan.x.values == [str(lora.resolve())]
    prompt = plan.apply(plan.cells[0])["prompt"]
    assert "<lora:epoch10:1>" in prompt
    assert plan.lora_overrides == {"epoch10": str(lora.resolve())}


def test_a_path_inside_a_configured_lora_folder_is_accepted(folders):
    lora = touch(folders[1] / "style.safetensors")
    plan = plan_for(quoted(lora), folders)
    assert plan.lora_overrides == {"style": str(lora.resolve())}


def test_a_configured_folder_works_without_a_lora_folder_option(folders):
    lora = touch(folders[1] / "style.safetensors")
    plan = xyz.build_plan(
        "txt2img",
        {"prompt": "a cat", "seed": 1},
        {"type": "lora", "values": quoted(lora)},
        ctx={"lora_roots": [str(folders[1])]},
    )
    assert plan.lora_overrides == {"style": str(lora.resolve())}


def test_a_path_outside_every_folder_is_rejected(folders):
    lora = touch(folders[2] / "evil.safetensors")
    with pytest.raises(xyz.AxisError) as caught:
        plan_for(quoted(lora), folders)
    assert caught.value.axis == "x"
    assert "not inside" in str(caught.value)


def test_dot_dot_out_of_the_folder_is_rejected(folders):
    touch(folders[2] / "evil.safetensors")
    sneaky = str(folders[0] / ".." / "outside" / "evil.safetensors")
    with pytest.raises(xyz.AxisError):
        plan_for(quoted(sneaky), folders)


def test_dot_dot_that_stays_inside_is_fine(folders):
    lora = touch(folders[0] / "one.safetensors")
    roundabout = str(folders[0] / "sub" / ".." / "one.safetensors")
    plan = plan_for(quoted(roundabout), folders)
    assert plan.x.values == [str(lora.resolve())]


def test_a_sibling_with_the_same_prefix_is_not_inside(folders, tmp_path):
    sibling = tmp_path / "scanned-evil"
    lora = touch(sibling / "x.safetensors")
    with pytest.raises(xyz.AxisError):
        plan_for(quoted(lora), folders)


def test_a_missing_file_is_rejected(folders):
    with pytest.raises(xyz.AxisError):
        plan_for(quoted(folders[0] / "ghost.safetensors"), folders)


def test_a_non_model_file_is_rejected(folders):
    text = folders[0] / "notes.txt"
    text.write_text("hi")
    with pytest.raises(xyz.AxisError):
        plan_for(quoted(text), folders)


def test_a_lora_folder_that_is_not_a_folder_is_rejected(folders):
    lora = touch(folders[1] / "style.safetensors")
    with pytest.raises(xyz.AxisError):
        plan_for(quoted(lora), folders, {"lora_folder": str(folders[0] / "nope")})


def test_a_root_relative_path_is_treated_as_a_path_not_a_name(folders):
    assert xyz.is_lora_path("/etc/x.safetensors")
    assert xyz.is_lora_path("C:\\x.safetensors")
    assert not xyz.is_lora_path("style/foo.safetensors")
    assert not xyz.is_lora_path("None")
    with pytest.raises(xyz.AxisError):
        plan_for('"/etc/x.safetensors"', folders)


# ---------------------------------------------------------------------------
# tags and aliases
# ---------------------------------------------------------------------------
def test_paths_mix_with_listed_names_and_the_baseline(folders):
    lora = touch(folders[0] / "epoch10.safetensors")
    plan = plan_for(f"None, listed, {quoted(lora)}", folders, {"lora_axis_weight": 0.7})
    prompts = [plan.apply(cell)["prompt"] for cell in plan.cells]
    assert prompts[0] == "a cat"
    assert prompts[1] == "a cat <lora:listed:0.7>"
    assert prompts[2] == "a cat <lora:epoch10:0.7>"
    assert plan.x.labels == ["LoRA: None", "LoRA: listed", "LoRA: epoch10"]


def test_two_files_with_one_stem_get_different_aliases(folders):
    first = touch(folders[0] / "a" / "lora.safetensors")
    second = touch(folders[0] / "b" / "lora.safetensors")
    plan = plan_for(quoted(first, second), folders)
    overrides = plan.lora_overrides
    assert sorted(overrides) == ["lora", "lora~2"]
    assert set(overrides.values()) == {str(first.resolve()), str(second.resolve())}
    tags = [plan.apply(cell)["prompt"] for cell in plan.cells]
    assert tags == ["a cat <lora:lora:1>", "a cat <lora:lora~2:1>"]


def test_an_alias_does_not_take_a_listed_name(folders):
    lora = touch(folders[0] / "listed.safetensors")
    plan = plan_for(f"listed, {quoted(lora)}", folders)
    assert plan.lora_overrides == {"listed~2": str(lora.resolve())}


def test_lora_refs_list_every_tag_the_job_can_use(folders):
    lora = touch(folders[0] / "epoch10.safetensors")
    plan = plan_for(
        f"None, {quoted(lora)}",
        folders,
        request={"prompt": "a cat <lora:tab:0.5>", "seed": 1},
    )
    assert plan.lora_refs() == ["epoch10", "tab"]


# ---------------------------------------------------------------------------
# order and options
# ---------------------------------------------------------------------------
def coords(plan):
    return [cell.coords for cell in plan.cells]


def test_lora_major_runs_every_seed_of_one_lora_before_the_next(folders):
    plan = plan_for(
        "None, listed",
        folders,
        {"lora_major": True},
        y={"type": "seed", "values": "1, 2, 3"},
    )
    assert coords(plan) == [
        (0, 0, 0), (0, 1, 0), (0, 2, 0),
        (1, 0, 0), (1, 1, 0), (1, 2, 0),
    ]
    # The grid itself is the same shape either way.
    assert plan.shape == (2, 3, 1)


def test_without_lora_major_x_runs_fastest(folders):
    plan = plan_for("None, listed", folders, y={"type": "seed", "values": "1, 2"})
    assert coords(plan) == [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]


def test_absent_options_change_nothing():
    request = {"prompt": "a cat <lora:one:0.8>", "seed": 1, "subseed": 2}
    x = {"type": "lora", "values": "None, one"}
    y = {"type": "seed", "values": "1, 2"}
    old = xyz.build_plan("txt2img", request, x, y)
    new = xyz.build_plan(
        "txt2img",
        request,
        x,
        y,
        options={"lora_folder": None, "lora_major": False, "preload": "off"},
    )
    assert coords(old) == coords(new)
    assert old.options == new.options == xyz.normalise_options(None)
    assert [old.apply(c) for c in old.cells] == [new.apply(c) for c in new.cells]
    assert old.lora_overrides == {}


def test_preload_must_be_off_ram_or_vram():
    assert xyz.normalise_options({"preload": "ram"})["preload"] == "ram"
    assert xyz.normalise_options({"preload": "VRAM"})["preload"] == "vram"
    assert "preload" not in xyz.normalise_options({"preload": "off"})
    with pytest.raises(xyz.AxisError):
        xyz.normalise_options({"preload": "disk"})


def test_the_api_body_accepts_and_drops_the_new_keys():
    from lunar.server.api import XyzBody, _xyz_options

    plain = XyzBody.model_validate({})
    assert set(_xyz_options(plain.options)) == {
        "draw_legend",
        "keep_random_seeds",
        "save_cells",
        "include_subgrids",
        "lora_axis_weight",
    }
    full = XyzBody.model_validate(
        {"options": {"lora_folder": "D:/x", "lora_major": True, "preload": "vram"}}
    )
    options = _xyz_options(full.options)
    assert options["lora_folder"] == "D:/x"
    assert options["lora_major"] is True
    assert options["preload"] == "vram"


def test_the_setting_is_declared():
    import yaml

    from lunar.core import paths, settings_schema

    data = yaml.safe_load(paths.DEFAULTS_FILE.read_text(encoding="utf-8"))
    assert data["validation"]["lora_folder"] == ""
    items = {item["key"]: item for item in settings_schema.ITEMS}
    assert items["validation.lora_folder"]["type"] == "path"


def test_an_alias_does_not_take_a_name_the_prompt_uses(folders):
    lora = touch(folders[0] / "style.safetensors")
    plan = plan_for(
        quoted(lora), folders, request={"prompt": "a cat <lora:style:0.5>", "seed": 1}
    )
    assert plan.lora_overrides == {"style~2": str(lora.resolve())}
