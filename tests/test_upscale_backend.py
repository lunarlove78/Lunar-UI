"""The upscale-after-generation feature, the max-side cap, and JPEG saving.

Nothing here loads a model, boots comfy or touches the GPU. The one place
that would -- the actual upscaler pass -- is stubbed with a plain PIL resize,
because what this file is checking is the geometry, the infotext and the
plumbing around it, all of which are the parts that go wrong.
"""

import shutil

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lunar.core import paths
from lunar.engine import extras, output, pipeline
from lunar.server.app import create_app
from lunar.worker import main as worker_main


# ---------------------------------------------------------------------------
# max_side
# ---------------------------------------------------------------------------
def test_no_max_side_leaves_the_factor_alone():
    assert extras.clamp_factor(1024, 1536, 2.0, 0) == 2.0


def test_max_side_reduces_the_factor_to_fit_the_longest_side():
    # 1024x1536 at x2 would be 3072 tall; 2048/1536 is the factor that fits.
    assert extras.clamp_factor(1024, 1536, 2.0, 2048) == pytest.approx(2048 / 1536)


def test_max_side_does_not_raise_a_factor_that_already_fits():
    assert extras.clamp_factor(512, 512, 1.5, 4096) == 1.5


def test_max_side_never_downscales_a_source_already_over_it():
    assert extras.clamp_factor(4000, 3000, 2.0, 2048) == 1.0


def test_plan_sizes_applies_max_side_in_scale_by():
    assert extras.plan_sizes(1024, 1536, extras.RESIZE_BY, 2.0, max_side=2048) == (
        1365,
        2048,
        None,
    )


def test_plan_sizes_ignores_max_side_in_scale_to():
    assert extras.plan_sizes(
        512, 512, extras.RESIZE_TO, 2.0, 4096, 4096, False, max_side=1024
    ) == (4096, 4096, None)


def test_the_extras_request_defaults_to_no_ceiling():
    assert extras.ExtrasRequest().max_side == 0


# ---------------------------------------------------------------------------
# upscale_image: the reusable, no-saving pass
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_upscaler(monkeypatch):
    """``upscale_one`` as a plain Lanczos resize, so comfy stays unimported."""
    calls: list[tuple] = []

    def stub(image, name, width, height):
        calls.append((name, int(width), int(height)))
        return image.resize((int(width), int(height)), Image.LANCZOS)

    monkeypatch.setattr(extras, "upscale_one", stub)
    return calls


def source(width=16, height=24):
    return Image.new("RGB", (width, height), (90, 120, 200))


def test_upscale_image_returns_the_bigger_picture_and_its_line(fake_upscaler):
    result, line = extras.upscale_image(source(), extras.ExtrasRequest())
    assert result.size == (32, 48)
    assert line == "Postprocess upscale by: 2, Postprocess upscaler: Lanczos"
    assert fake_upscaler == [("Lanczos", 32, 48)]


def test_upscale_image_writes_nothing(fake_upscaler, monkeypatch):
    monkeypatch.setattr(
        output, "save_image", lambda *a, **k: pytest.fail("nothing may be saved")
    )
    extras.upscale_image(source(), extras.ExtrasRequest())


def test_upscale_image_honours_max_side(fake_upscaler):
    request = extras.ExtrasRequest(upscaling_resize=4.0, max_side=48)
    result, _ = extras.upscale_image(source(16, 24), request)
    assert result.size == (32, 48)


def test_upscale_image_reports_a_size_when_scaling_to(fake_upscaler):
    request = extras.ExtrasRequest(
        resize_mode=extras.RESIZE_TO,
        upscaling_resize_w=64,
        upscaling_resize_h=64,
        upscaling_crop=False,
    )
    result, line = extras.upscale_image(source(), request)
    assert result.size == (64, 64)
    assert line.startswith("Postprocess upscale to: 64x64")


def test_a_second_upscaler_runs_and_is_named(fake_upscaler):
    request = extras.ExtrasRequest(
        upscaler_2="Nearest", extras_upscaler_2_visibility=0.5
    )
    _, line = extras.upscale_image(source(), request)
    assert [name for name, _, _ in fake_upscaler] == ["Lanczos", "Nearest"]
    assert "Postprocess upscaler 2: Nearest" in line
    assert "Postprocess upscaler 2 visibility: 0.5" in line


def test_a_second_upscaler_at_zero_visibility_does_not_run(fake_upscaler):
    request = extras.ExtrasRequest(upscaler_2="Nearest")
    _, line = extras.upscale_image(source(), request)
    assert [name for name, _, _ in fake_upscaler] == ["Lanczos"]
    assert "upscaler 2" not in line


def test_upscale_steps_counts_the_blend():
    assert extras.upscale_steps(extras.ExtrasRequest()) == 1
    assert (
        extras.upscale_steps(
            extras.ExtrasRequest(upscaler_2="Nearest", extras_upscaler_2_visibility=1.0)
        )
        == 2
    )


# ---------------------------------------------------------------------------
# the generation-side hook
# ---------------------------------------------------------------------------
def test_an_absent_upscale_block_is_no_upscale():
    assert pipeline.upscale_request(pipeline.Txt2ImgRequest()) is None


def test_a_disabled_upscale_block_is_no_upscale():
    request = pipeline.Txt2ImgRequest(
        upscale={"enabled": False, "upscaler_1": "Lanczos"}
    )
    assert pipeline.upscale_request(request) is None


def test_an_enabled_block_becomes_a_non_saving_extras_request():
    request = pipeline.Txt2ImgRequest(
        upscale={
            "enabled": True,
            "upscaling_resize": 1.5,
            "max_side": 2048,
            "upscaler_1": "Nearest",
        }
    )
    built = pipeline.upscale_request(request)
    assert isinstance(built, extras.ExtrasRequest)
    assert built.save is False
    assert built.upscaling_resize == 1.5
    assert built.max_side == 2048
    assert built.upscaler_1 == "Nearest"


def test_junk_keys_in_the_block_are_dropped():
    request = pipeline.Txt2ImgRequest(
        upscale={"enabled": True, "image": "xxx", "job_id": "nope", "bogus": 1}
    )
    built = pipeline.upscale_request(request)
    assert built.image == ""
    assert built.job_id == "extras"


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------
@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def test_an_unknown_upscaler_in_an_enabled_block_is_a_422(client):
    body = {"prompt": "a cat", "upscale": {"enabled": True, "upscaler_1": "Nope"}}
    response = client.post("/api/txt2img", json=body)
    assert response.status_code == 422
    assert "Nope" in response.text


def test_an_unknown_upscaler_in_a_disabled_block_is_ignored(client):
    body = {"prompt": "a cat", "upscale": {"enabled": False, "upscaler_1": "Nope"}}
    # 503: no worker. Getting that far means validation let it through.
    assert client.post("/api/txt2img", json=body).status_code == 503


def test_a_known_upscaler_passes_validation(client):
    body = {"prompt": "a cat", "upscale": {"enabled": True, "upscaler_1": "Lanczos"}}
    assert client.post("/api/txt2img", json=body).status_code == 503


def test_max_side_is_range_checked(client):
    body = {"prompt": "a cat", "upscale": {"max_side": -1}}
    assert client.post("/api/txt2img", json=body).status_code == 422


def test_extras_accepts_max_side(client):
    from tests.test_extras import png_base64

    body = {"image": png_base64(), "max_side": 2048}
    assert client.post("/api/extras", json=body).status_code == 503


# ---------------------------------------------------------------------------
# saving: always_jpg and jpg_quality
# ---------------------------------------------------------------------------
@pytest.fixture
def saving(monkeypatch, tmp_path):
    """A throwaway settings object and a day folder under ``tmp/``."""
    from lunar.core import settings as settings_module

    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=tmp_path / "user.yaml"
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)

    target = paths.TMP_DIR / "test_upscale_backend"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(output, "day_folder", lambda kind="txt2img": target)
    # `relative` is measured from the outputs root, so that moves here too.
    monkeypatch.setattr(output, "outputs_root", lambda: paths.TMP_DIR)
    try:
        yield replacement, target
    finally:
        shutil.rmtree(target, ignore_errors=True)


def test_the_shipped_defaults_are_png_at_quality_92(saving):
    settings, _ = saving
    assert settings.get_bool("saving.always_jpg", True) is False
    assert settings.get_int("saving.jpg_quality", 0) == 92
    assert output.always_jpg() is False
    assert output.jpeg_quality() == 92


def test_always_jpg_turns_a_normal_save_into_a_jpeg(saving):
    settings, folder = saving
    settings.set("saving.always_jpg", True)
    saved = output.save_image(source(32, 32), "a cat", 7)
    assert saved["name"] == f"t2i-{output.day_stamp()}-7.jpg"
    with Image.open(saved["path"]) as opened:
        assert opened.format == "JPEG"


def test_always_jpg_off_still_writes_a_png(saving):
    saved = output.save_image(source(32, 32), "a cat", 7)
    assert saved["name"] == f"t2i-{output.day_stamp()}-7.png"


def test_the_infotext_survives_always_jpg(saving):
    from lunar.server import image_info

    settings, _ = saving
    settings.set("saving.always_jpg", True)
    saved = output.save_image(source(32, 32), "a cat\nSteps: 20", 7)
    with Image.open(saved["path"]) as opened:
        text, _ = image_info.extract_infotext(opened)
    assert text == "a cat\nSteps: 20"


def test_jpg_quality_is_used_for_grids_too(saving):
    settings, folder = saving
    noisy = Image.effect_noise((64, 64), 40).convert("RGB")

    settings.set("saving.jpg_quality", 100)
    big = output.save_image(noisy, "", 1, kind="txt2img-grids", jpeg=True)
    settings.set("saving.jpg_quality", 5)
    small = output.save_image(noisy, "", 2, kind="txt2img-grids", jpeg=True)

    assert (folder / small["name"]).stat().st_size < (folder / big["name"]).stat().st_size


def test_an_out_of_range_quality_is_clamped(saving):
    settings, _ = saving
    settings.set("saving.jpg_quality", 900)
    assert output.jpeg_quality() == 100
    settings.set("saving.jpg_quality", 0)
    assert output.jpeg_quality() == 1


# ---------------------------------------------------------------------------
# the worker re-reads settings per job
# ---------------------------------------------------------------------------
def test_refresh_settings_picks_up_a_change_written_by_the_server(monkeypatch, tmp_path):
    from lunar.core import settings as settings_module

    user_file = tmp_path / "user.yaml"
    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=user_file
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)
    assert replacement.get_bool("saving.always_jpg", True) is False

    # What the server process would have written while the worker held the old
    # merged view in memory.
    user_file.write_text("saving:\n  always_jpg: true\n", encoding="utf-8")
    assert replacement.get_bool("saving.always_jpg", False) is False

    worker_main.refresh_settings()
    assert replacement.get_bool("saving.always_jpg", False) is True


def test_refresh_settings_survives_a_broken_user_file(monkeypatch, tmp_path):
    from lunar.core import settings as settings_module

    def explode():
        raise RuntimeError("user.yaml is half-written")

    monkeypatch.setattr(settings_module, "get_settings", explode)
    worker_main.refresh_settings()  # must not raise


class FakeConn:
    def __init__(self, messages):
        self.messages = list(messages)
        self.sent: list[dict] = []

    def recv(self):
        if not self.messages:
            raise EOFError
        return self.messages.pop(0)

    def send(self, message):
        self.sent.append(message)


class FakeQueue:
    def __init__(self):
        self.events: list[dict] = []

    def put(self, event):
        self.events.append(event)


class FakeEvent:
    def __init__(self):
        self.cleared = 0

    def clear(self):
        self.cleared += 1

    def is_set(self):
        return False


def test_the_dispatch_loop_refreshes_settings_for_a_job_but_not_a_ping(monkeypatch):
    refreshed: list[int] = []
    monkeypatch.setattr(worker_main, "refresh_settings", lambda: refreshed.append(1))
    monkeypatch.setattr(worker_main, "JOB_COMMANDS", ("noop_job",))
    monkeypatch.setattr(
        worker_main,
        "COMMANDS",
        {
            "ping": worker_main.cmd_ping,
            "noop_job": lambda _emit, _interrupt, **_kwargs: {"ok": True},
        },
    )

    conn = FakeConn(
        [
            {"cmd": "ping", "id": 1},
            {"cmd": "noop_job", "id": 2},
            {"cmd": "noop_job", "id": 3},
        ]
    )
    worker_main.worker_main(conn, FakeQueue(), FakeEvent())

    assert len(refreshed) == 2
    assert [m["ok"] for m in conn.sent] == [True, True, True]
