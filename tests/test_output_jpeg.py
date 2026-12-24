"""Grids are written as JPEG with the infotext in EXIF UserComment.

Everything is saved into ``tmp/`` under the project root rather than
``outputs/``, and nothing here needs a worker or a GPU.
"""

import shutil

import pytest

from lunar.core import paths
from lunar.engine import output
from lunar.server import image_info

INFOTEXT = (
    "a cat\nNegative prompt: blurry\nSteps: 20, Sampler: Euler a, CFG scale: 7, "
    'Seed: 1234, Size: 512x512, Script: X/Y/Z plot, X Type: Steps, X Values: "10, 20"'
)


@pytest.fixture
def folder(monkeypatch):
    target = paths.TMP_DIR / "test_output_jpeg"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(output, "day_folder", lambda kind="txt2img": target)
    # `relative` is measured from the outputs root, so that moves here too.
    monkeypatch.setattr(output, "outputs_root", lambda: paths.TMP_DIR)
    try:
        yield target
    finally:
        shutil.rmtree(target, ignore_errors=True)


def image(mode="RGB", size=(32, 24)):
    from PIL import Image

    return Image.new(mode, size, "red")


def test_a_grid_is_saved_as_jpg(folder):
    saved = output.save_image(image(), INFOTEXT, 1234, kind="txt2img-grids", jpeg=True)
    name = f"t2i-grid-{output.day_stamp()}-1234.jpg"
    assert saved["name"] == name
    assert saved["relative"].endswith(name)
    assert saved["url"] == "/" + saved["relative"]
    assert (folder / name).is_file()


def test_a_normal_image_is_still_a_png(folder):
    saved = output.save_image(image(), INFOTEXT, 7)
    assert saved["name"] == f"t2i-{output.day_stamp()}-7.png"
    assert set(saved) == {"path", "relative", "url", "name"}


def test_an_rgba_grid_is_converted_to_rgb(folder):
    from PIL import Image

    saved = output.save_image(
        image("RGBA"), INFOTEXT, 1, kind="txt2img-grids", jpeg=True
    )
    with Image.open(saved["path"]) as opened:
        assert opened.format == "JPEG"
        assert opened.mode == "RGB"


def test_the_infotext_survives_a_round_trip_through_exif(folder):
    from PIL import Image

    saved = output.save_image(image(), INFOTEXT, 1, kind="txt2img-grids", jpeg=True)
    with Image.open(saved["path"]) as opened:
        text, source = image_info.extract_infotext(opened)
    assert text == INFOTEXT
    assert source


def test_the_png_info_reader_parses_a_saved_grid(folder):
    saved = output.save_image(image(), INFOTEXT, 1, kind="txt2img-grids", jpeg=True)
    read = image_info.read((folder / saved["name"]).read_bytes())
    assert read["infotext"] == INFOTEXT
    assert read["format"] == "JPEG"
    assert read["params"]["steps"] == 20


def test_a_grid_with_no_infotext_still_saves(folder):
    saved = output.save_image(image(), "", 0, kind="txt2img-grids", jpeg=True)
    assert (folder / saved["name"]).is_file()


def test_a_repeated_seed_gets_a_counter(folder):
    output.save_image(image(), INFOTEXT, 2, kind="txt2img-grids", jpeg=True)
    second = output.save_image(image(), INFOTEXT, 2, kind="txt2img-grids", jpeg=True)
    third = output.save_image(image(), INFOTEXT, 2, kind="txt2img-grids", jpeg=True)
    stem = f"t2i-grid-{output.day_stamp()}-2"
    assert second["name"] == f"{stem}-2.jpg"
    assert third["name"] == f"{stem}-3.jpg"
