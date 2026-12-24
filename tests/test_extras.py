"""Extras: the size/crop/blend maths and the API's validation.

Nothing here loads a model or touches the GPU. The geometry is pure, and the
route is exercised against a worker-less app, so a 503 is the *success* case
for a request that got all the way past validation.
"""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lunar.engine import extras
from lunar.server.app import create_app


def png_base64(width: int = 16, height: int = 16, parameters: str | None = None) -> str:
    from PIL import PngImagePlugin

    buffer = io.BytesIO()
    info = None
    if parameters is not None:
        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", parameters)
    Image.new("RGB", (width, height), (90, 120, 200)).save(
        buffer, format="PNG", pnginfo=info
    )
    return base64.b64encode(buffer.getvalue()).decode()


# ---------------------------------------------------------------------------
# scale by
# ---------------------------------------------------------------------------
def test_scale_by_multiplies_the_source():
    assert extras.plan_sizes(100, 50, extras.RESIZE_BY, 2.0) == (200, 100, None)


def test_scale_by_rounds_rather_than_truncating():
    # 101 * 1.5 = 151.5, which truncation would make 151.
    width, height, crop = extras.plan_sizes(101, 52, extras.RESIZE_BY, 1.5)
    assert (width, height, crop) == (152, 78, None)


def test_scale_by_one_is_the_source_size():
    assert extras.plan_sizes(320, 200, extras.RESIZE_BY, 1.0) == (320, 200, None)


def test_scale_by_never_produces_a_zero_side():
    width, height, _ = extras.plan_sizes(1, 1, extras.RESIZE_BY, 1.0)
    assert (width, height) == (1, 1)


# ---------------------------------------------------------------------------
# scale to
# ---------------------------------------------------------------------------
def test_scale_to_without_crop_is_exactly_the_box():
    assert extras.plan_sizes(100, 50, extras.RESIZE_TO, 2.0, 640, 480, False) == (
        640,
        480,
        None,
    )


def test_scale_to_with_crop_covers_then_trims():
    # 100x50 into 640x480: cover needs 9.6x, so 960x480, and 320 comes off the
    # width, 160 from each side.
    width, height, crop = extras.plan_sizes(100, 50, extras.RESIZE_TO, 2.0, 640, 480, True)
    assert (width, height) == (960, 480)
    assert crop == (160, 0, 800, 480)
    assert (crop[2] - crop[0], crop[3] - crop[1]) == (640, 480)


def test_scale_to_with_crop_trims_the_height_when_the_source_is_tall():
    width, height, crop = extras.plan_sizes(50, 100, extras.RESIZE_TO, 2.0, 640, 480, True)
    assert (width, height) == (640, 1280)
    assert crop == (0, 400, 640, 880)


def test_scale_to_with_crop_on_a_matching_ratio_needs_no_trim():
    width, height, crop = extras.plan_sizes(100, 50, extras.RESIZE_TO, 2.0, 400, 200, True)
    assert (width, height) == (400, 200)
    assert crop == (0, 0, 400, 200)


def test_scale_to_ignores_the_factor():
    by = extras.plan_sizes(100, 100, extras.RESIZE_TO, 8.0, 512, 512, False)
    assert by == (512, 512, None)


# ---------------------------------------------------------------------------
# the crop box
# ---------------------------------------------------------------------------
def test_center_crop_box_is_centred():
    assert extras.center_crop_box(100, 100, 40, 20) == (30, 40, 70, 60)


def test_center_crop_box_never_exceeds_the_source():
    assert extras.center_crop_box(30, 30, 100, 100) == (0, 0, 30, 30)


def test_center_crop_box_on_an_odd_remainder_leans_to_the_top_left():
    assert extras.center_crop_box(101, 101, 100, 100) == (0, 0, 100, 100)


def test_a_planned_crop_actually_cuts_that_size_out_of_a_real_image():
    width, height, crop = extras.plan_sizes(80, 40, extras.RESIZE_TO, 2.0, 200, 200, True)
    picture = Image.new("RGB", (width, height))
    assert picture.crop(crop).size == (200, 200)


# ---------------------------------------------------------------------------
# passes
# ---------------------------------------------------------------------------
def test_no_pass_is_needed_when_the_source_is_already_big_enough():
    assert extras.passes_needed(1024, 1024, 512, 512, 4.0) == 0


def test_one_pass_of_a_4x_model_covers_a_2x_request():
    assert extras.passes_needed(512, 512, 1024, 1024, 4.0) == 1


def test_a_2x_model_needs_three_passes_for_8x():
    assert extras.passes_needed(128, 128, 1024, 1024, 2.0) == 3


def test_passes_are_capped():
    assert extras.passes_needed(64, 64, 100_000, 100_000, 2.0) == extras.MAX_PASSES
    assert extras.passes_needed(64, 64, 100_000, 100_000, 2.0, limit=1) == 1


def test_a_model_that_does_not_enlarge_still_runs_once_if_it_is_needed():
    assert extras.passes_needed(64, 64, 128, 128, 1.0) == 1
    assert extras.passes_needed(64, 64, 32, 32, 1.0) == 0


def test_one_side_short_is_enough_to_need_a_pass():
    assert extras.passes_needed(1024, 256, 1024, 1024, 2.0) == 2


# ---------------------------------------------------------------------------
# the blend
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value, expected",
    [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (-1.0, 0.0), (2.0, 1.0), ("x", 0.0), (None, 0.0)],
)
def test_blend_alpha_clamps(value, expected):
    assert extras.blend_alpha(value) == expected


def test_blending_at_zero_keeps_the_first_result():
    first = Image.new("RGB", (4, 4), (10, 20, 30))
    second = Image.new("RGB", (4, 4), (200, 200, 200))
    assert Image.blend(first, second, extras.blend_alpha(0.0)).getpixel((0, 0)) == (
        10,
        20,
        30,
    )


def test_blending_at_one_is_the_second_result():
    first = Image.new("RGB", (4, 4), (10, 20, 30))
    second = Image.new("RGB", (4, 4), (200, 200, 200))
    assert Image.blend(first, second, extras.blend_alpha(1.0)).getpixel((0, 0)) == (
        200,
        200,
        200,
    )


def test_blending_halfway_is_the_midpoint():
    first = Image.new("RGB", (4, 4), (0, 0, 0))
    second = Image.new("RGB", (4, 4), (100, 100, 100))
    assert Image.blend(first, second, extras.blend_alpha(0.5)).getpixel((0, 0)) == (
        50,
        50,
        50,
    )


# ---------------------------------------------------------------------------
# infotext
# ---------------------------------------------------------------------------
def test_the_scale_by_line_reads_like_a1111():
    line = extras.postprocess_lines(extras.RESIZE_BY, 2.0, 400, 400, "Lanczos")
    assert line == "Postprocess upscale by: 2, Postprocess upscaler: Lanczos"


def test_the_scale_to_line_names_the_size():
    line = extras.postprocess_lines(extras.RESIZE_TO, 2.0, 640, 480, "Nearest")
    assert line == "Postprocess upscale to: 640x480, Postprocess upscaler: Nearest"


def test_the_second_upscaler_is_named_only_when_it_contributes():
    with_second = extras.postprocess_lines(
        extras.RESIZE_BY, 2.0, 4, 4, "Lanczos", "Nearest", 0.5
    )
    assert "Postprocess upscaler 2: Nearest" in with_second
    assert "Postprocess upscaler 2 visibility: 0.5" in with_second

    invisible = extras.postprocess_lines(
        extras.RESIZE_BY, 2.0, 4, 4, "Lanczos", "Nearest", 0.0
    )
    assert "upscaler 2" not in invisible
    none = extras.postprocess_lines(extras.RESIZE_BY, 2.0, 4, 4, "Lanczos", "None", 1.0)
    assert "upscaler 2" not in none


def test_the_source_infotext_is_kept_above_our_line():
    text = extras.append_infotext("a prompt\nSteps: 20", "Postprocess upscale by: 2")
    assert text == "a prompt\nSteps: 20\nPostprocess upscale by: 2"


def test_an_image_with_no_infotext_gets_only_our_line():
    assert extras.append_infotext("", "Postprocess upscale by: 2") == (
        "Postprocess upscale by: 2"
    )


# ---------------------------------------------------------------------------
# the API
# ---------------------------------------------------------------------------
@pytest.fixture()
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def test_extras_defaults():
    from lunar.server.api import ExtrasBody

    body = ExtrasBody()
    assert body.resize_mode == 0
    assert body.upscaling_resize == 2.0
    assert body.upscaling_crop is True
    assert body.upscaler_2 == "None"
    assert body.extras_upscaler_2_visibility == 0.0


def test_extras_rejects_a_bad_base64_image(client):
    assert client.post("/api/extras", json={"image": "not an image!!"}).status_code == 400


def test_extras_rejects_base64_that_is_not_an_image(client):
    raw = base64.b64encode(b"these are not the pixels you are looking for").decode()
    assert client.post("/api/extras", json={"image": raw}).status_code == 400


def test_extras_requires_an_image(client):
    assert client.post("/api/extras", json={}).status_code == 400


@pytest.mark.parametrize(
    "field, value",
    [
        ("resize_mode", 2),
        ("resize_mode", -1),
        ("upscaling_resize", 0.5),
        ("upscaling_resize", 8.5),
        ("upscaling_resize_w", 63),
        ("upscaling_resize_w", 8193),
        ("upscaling_resize_h", 63),
        ("upscaling_resize_h", 8193),
        ("extras_upscaler_2_visibility", -0.1),
        ("extras_upscaler_2_visibility", 1.1),
    ],
)
def test_extras_out_of_range_values_are_a_422(client, field, value):
    body = {"image": png_base64(), field: value}
    assert client.post("/api/extras", json=body).status_code == 422


@pytest.mark.parametrize("field", ["upscaler_1", "upscaler_2"])
def test_extras_refuses_an_unknown_upscaler(client, field):
    body = {"image": png_base64(), field: "definitely not installed"}
    assert client.post("/api/extras", json=body).status_code == 422


@pytest.mark.parametrize("field", ["upscaler_1", "upscaler_2"])
def test_extras_refuses_a_latent_mode(client, field):
    body = {"image": png_base64(), field: "Latent (bicubic)"}
    assert client.post("/api/extras", json=body).status_code == 422


def test_extras_refuses_an_empty_upscaler_name(client):
    body = {"image": png_base64(), "upscaler_1": "  "}
    assert client.post("/api/extras", json=body).status_code == 422


def test_extras_needs_a_worker_once_the_request_is_valid(client):
    body = {"image": png_base64(), "upscaler_1": "Lanczos", "upscaler_2": "Nearest"}
    response = client.post("/api/extras", json=body)
    assert response.status_code == 503, response.text


def test_extras_accepts_a_data_url_prefix(client):
    body = {"image": "data:image/png;base64," + png_base64()}
    # 503 rather than 400: the image was read, there is just nothing to run it
    assert client.post("/api/extras", json=body).status_code == 503


def test_the_upscaler_list_extras_accepts_has_no_latent_modes():
    from lunar.server.api import _extras_upscaler_names

    names = _extras_upscaler_names()
    assert "Lanczos" in names and "Nearest" in names and "None" in names
    assert not any(name.startswith("Latent") for name in names)


# ---------------------------------------------------------------------------
# the request object
# ---------------------------------------------------------------------------
def test_every_extras_field_is_exposed_on_the_request_body():
    import dataclasses

    from lunar.server.api import ExtrasBody

    body_fields = set(ExtrasBody.model_fields)
    request_fields = {f.name for f in dataclasses.fields(extras.ExtrasRequest)}
    assert request_fields - body_fields == {"job_id", "extra"}


def test_the_worker_knows_the_extras_command():
    from lunar.worker import main as worker_main

    assert "extras" in worker_main.COMMANDS
    assert "extras" in worker_main.JOB_COMMANDS


def test_extras_has_its_own_filename_prefix_not_its_own_folder():
    """Extras shares the day folder with everything else now."""
    from lunar.core import settings_schema
    from lunar.engine import output

    assert output.prefix_for("extras") == "ext"
    assert "paths.extras_samples" not in settings_schema.keys()
