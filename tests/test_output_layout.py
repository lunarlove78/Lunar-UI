"""The on-disk layout: outputs/<YYMMDD>/<prefix>-<YYMMDD>-<seed>.

One folder per day, and nothing below it -- the prefix is what says which tab
wrote an image. Everything is written under ``tmp/`` rather than ``outputs/``,
and nothing here needs a worker or a GPU.
"""

import shutil
from pathlib import Path

import pytest

from lunar.core import paths
from lunar.engine import output

KINDS = [
    ("txt2img", "t2i"),
    ("img2img", "i2i"),
    ("inpaint", "inpa"),
    ("extras", "ext"),
    ("txt2img-grids", "t2i-grid"),
    ("img2img-grids", "i2i-grid"),
]


@pytest.fixture
def outputs(monkeypatch, tmp_path):
    """A throwaway settings object with its outputs root under ``tmp/``."""
    from lunar.core import settings as settings_module

    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=tmp_path / "user.yaml"
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)

    root = paths.TMP_DIR / "test_output_layout"
    shutil.rmtree(root, ignore_errors=True)
    replacement.set("paths.outputs", str(root))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def image():
    from PIL import Image

    return Image.new("RGB", (16, 16), "red")


@pytest.mark.parametrize("kind,prefix", KINDS)
def test_each_kind_has_its_own_prefix(outputs, kind, prefix):
    assert output.prefix_for(kind) == prefix


@pytest.mark.parametrize("kind,prefix", KINDS)
def test_every_kind_shares_one_day_folder(outputs, kind, prefix):
    assert output.day_folder(kind) == outputs / output.day_stamp()


@pytest.mark.parametrize("kind,prefix", KINDS)
def test_a_save_lands_in_the_day_folder_under_its_own_name(outputs, kind, prefix):
    stamp = output.day_stamp()
    saved = output.save_image(image(), "a cat", 1234567890, kind=kind)

    assert saved["name"] == f"{prefix}-{stamp}-67890.png"
    assert (outputs / stamp / saved["name"]).is_file()


def test_no_subfolder_is_made_below_the_day_folder(outputs):
    for kind, _prefix in KINDS:
        output.save_image(image(), "", 11111, kind=kind)
    day = outputs / output.day_stamp()
    assert [entry.name for entry in day.iterdir() if entry.is_dir()] == []
    assert len(list(day.iterdir())) == len(KINDS)


def test_the_day_stamp_is_six_digits(outputs):
    assert len(output.day_stamp()) == 6 and output.day_stamp().isdigit()


@pytest.mark.parametrize(
    "seed,tail",
    [(1234567890, "67890"), (12345, "12345"), (7, "7"), (-1, "1"), (0, "0")],
)
def test_the_name_carries_the_last_five_digits_of_the_seed(seed, tail):
    assert output.seed_tail(seed) == tail


def test_a_repeated_seed_gets_a_counter(outputs):
    stamp = output.day_stamp()
    first = output.save_image(image(), "", 42, kind="txt2img")
    second = output.save_image(image(), "", 42, kind="txt2img")
    third = output.save_image(image(), "", 42, kind="txt2img")

    assert first["name"] == f"t2i-{stamp}-42.png"
    assert second["name"] == f"t2i-{stamp}-42-2.png"
    assert third["name"] == f"t2i-{stamp}-42-3.png"


def test_two_kinds_with_the_same_seed_do_not_collide(outputs):
    """The prefix keeps them apart, so neither needs a counter."""
    stamp = output.day_stamp()
    first = output.save_image(image(), "", 42, kind="txt2img")
    second = output.save_image(image(), "", 42, kind="img2img")

    assert first["name"] == f"t2i-{stamp}-42.png"
    assert second["name"] == f"i2i-{stamp}-42.png"


def test_an_unknown_kind_falls_back_to_txt2img(outputs):
    assert output.prefix_for("nonsense") == "t2i"


def test_the_per_tab_folder_settings_are_gone(outputs):
    from lunar.core import settings_schema

    assert not hasattr(output, "subfolder")
    for key in (
        "paths.txt2img_samples",
        "paths.img2img_samples",
        "paths.inpaint_samples",
        "paths.extras_samples",
        "paths.txt2img_grids",
        "paths.img2img_grids",
    ):
        assert key not in settings_schema.keys()


def test_a_stale_user_yaml_with_the_old_keys_still_loads(monkeypatch, tmp_path):
    """Someone who changed a subfolder once must not get an error now."""
    from lunar.core import settings as settings_module

    (tmp_path / "user.yaml").write_text(
        "paths:\n  txt2img_samples: mine\n  txt2img_grids: my-grids\n",
        encoding="utf-8",
    )
    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=tmp_path / "user.yaml"
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)

    root = paths.TMP_DIR / "test_output_layout_stale"
    shutil.rmtree(root, ignore_errors=True)
    replacement.set("paths.outputs", str(root))
    try:
        saved = output.save_image(image(), "", 9, kind="txt2img")
        assert (root / output.day_stamp() / saved["name"]).is_file()
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# an outputs folder outside the Lunar root
# ---------------------------------------------------------------------------
@pytest.fixture
def elsewhere(monkeypatch, tmp_path):
    """An outputs root that is *not* under the project root.

    ``paths.ROOT`` is moved to a sibling folder rather than the outputs folder
    being moved off the drive, so the test writes nothing outside the project
    while still exercising the case the old code raised ValueError on.
    """
    from lunar.core import settings as settings_module

    fake_root = tmp_path / "lunar-root"
    fake_root.mkdir()
    images = tmp_path / "somewhere-else" / "images"

    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=fake_root / "user.yaml"
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)
    monkeypatch.setattr(paths, "ROOT", fake_root)
    replacement.set("paths.outputs", str(images))

    assert not paths.is_inside_root(images)
    return images


def test_an_outputs_folder_outside_the_root_still_saves(elsewhere):
    stamp = output.day_stamp()
    saved = output.save_image(image(), "a cat", 1234567890, kind="txt2img")

    assert (elsewhere / stamp / saved["name"]).is_file()
    assert saved["path"] == str(elsewhere / stamp / saved["name"])


def test_the_relative_path_and_url_stay_mount_shaped(elsewhere):
    stamp = output.day_stamp()
    saved = output.save_image(image(), "", 42, kind="txt2img")

    assert saved["relative"] == f"outputs/{stamp}/{saved['name']}"
    assert saved["url"] == f"/outputs/{stamp}/{saved['name']}"


def test_the_returned_relative_resolves_back_to_the_real_file(elsewhere):
    from lunar.server import api

    saved = output.save_image(image(), "", 42, kind="txt2img")
    found = api._resolve_outputs_path(saved["relative"], elsewhere.resolve())

    assert found == Path(saved["path"]).resolve()
    assert found.is_file()


def test_an_escape_out_of_the_outputs_folder_is_still_refused(elsewhere):
    from fastapi import HTTPException

    from lunar.server import api

    elsewhere.mkdir(parents=True, exist_ok=True)
    for attempt in ("../secret.png", "outputs/../../secret.png"):
        with pytest.raises(HTTPException) as raised:
            api._resolve_outputs_path(attempt, elsewhere.resolve())
        assert raised.value.status_code == 400
