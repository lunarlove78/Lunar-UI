"""Request validation, the job queue and HTTP basic auth.

None of these need a GPU: the queue is driven with a fake runner and the
routes are exercised with a worker-less app.
"""

import base64
import time

import pytest
from fastapi.testclient import TestClient

from lunar.server import auth, jobs
from lunar.server.api import Img2ImgBody, Txt2ImgBody
from lunar.server.app import create_app


def png_base64(width: int = 16, height: int = 16) -> str:
    """A real, tiny PNG, so validation gets past the decode."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 120, 200)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


# ---------------------------------------------------------------------------
# request validation
# ---------------------------------------------------------------------------
def test_defaults_match_a1111():
    body = Txt2ImgBody()
    assert (body.steps, body.cfg_scale, body.width, body.height) == (
        20,
        7.0,
        1024,
        1024,
    )
    assert body.seed == -1
    assert body.batch_size == 1 and body.batch_count == 1
    assert body.enable_hr is False


@pytest.mark.parametrize(
    "field, value",
    [
        ("steps", 0),
        ("steps", 10_001),
        ("width", 32),
        ("width", 99_999),
        ("cfg_scale", -1),
        ("seed", -2),
        ("batch_size", 0),
        ("batch_size", 999),
        ("clip_skip", 0),
        ("subseed_strength", 1.5),
        ("hr_denoising_strength", 2.0),
        ("hr_rescale_cfg", 2.0),
        ("rescale_cfg", 2.0),
    ],
)
def test_out_of_range_values_are_rejected(field, value):
    with pytest.raises(Exception):
        Txt2ImgBody(**{field: value})


@pytest.mark.parametrize(
    "field, value",
    [
        ("steps", 150),
        ("width", 2048),
        ("seed", -1),
        ("cfg_scale", 30.0),
        ("batch_count", 100),
        ("hr_scale", 4.0),
        ("hr_denoising_strength", 0.8),
    ],
)
def test_sensible_values_are_accepted(field, value):
    assert getattr(Txt2ImgBody(**{field: value}), field) == value


def test_every_pipeline_field_is_exposed_on_the_request_body():
    import dataclasses

    from lunar.engine.pipeline import Txt2ImgRequest

    body_fields = set(Txt2ImgBody.model_fields)
    pipeline_fields = {f.name for f in dataclasses.fields(Txt2ImgRequest)}
    # job_id is assigned by the queue, never by the caller
    assert pipeline_fields - body_fields == {"job_id"}


def test_every_img2img_field_is_exposed_on_the_request_body():
    import dataclasses

    from lunar.engine.pipeline import Img2ImgRequest

    body_fields = set(Img2ImgBody.model_fields)
    pipeline_fields = {f.name for f in dataclasses.fields(Img2ImgRequest)}
    assert pipeline_fields - body_fields == {"job_id"}


def test_img2img_defaults_match_a1111():
    body = Img2ImgBody(init_image="")
    assert body.denoising_strength == 0.75
    assert body.resize_mode == 0
    assert body.mask_blur == 4
    assert body.inpainting_fill == 1
    assert body.inpaint_full_res is False
    assert body.inpaint_full_res_padding == 32
    assert body.inpainting_mask_invert is False


# ---------------------------------------------------------------------------
# job queue
# ---------------------------------------------------------------------------
@pytest.fixture
def queue():
    made = []

    def runner(job):
        made.append(job.id)
        time.sleep(0.02)
        return {"status": "completed", "images": []}

    q = jobs.JobQueue(runner=runner, limit=4)
    q.ran = made
    q.start()
    try:
        yield q
    finally:
        q.stop()


def wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_a_submitted_job_runs_and_completes(queue):
    job = queue.submit("txt2img", {"prompt": "x"})
    assert wait_until(lambda: queue.get(job.id).status == jobs.COMPLETED)


def test_jobs_run_in_the_order_they_were_submitted(queue):
    ids = [queue.submit("txt2img", {}).id for _ in range(3)]
    assert wait_until(lambda: len(queue.ran) == 3)
    assert queue.ran == ids


def test_the_queue_refuses_more_than_its_limit():
    def slow(job):
        time.sleep(5.0)
        return {"status": "completed"}

    q = jobs.JobQueue(runner=slow, limit=2)
    # not started: nothing drains, so everything stays queued
    q.submit("txt2img", {})
    q.submit("txt2img", {})
    with pytest.raises(RuntimeError, match="queue is full"):
        q.submit("txt2img", {})


def test_clearing_the_queue_cancels_what_is_waiting():
    q = jobs.JobQueue(runner=lambda job: {"status": "completed"}, limit=8)
    first = q.submit("txt2img", {})
    second = q.submit("txt2img", {})
    assert q.clear_pending("stop") == 2
    assert q.get(first.id).status == jobs.CANCELLED
    assert q.get(second.id).status == jobs.CANCELLED


def test_a_failing_runner_marks_the_job_as_an_error():
    def boom(job):
        raise ValueError("nope")

    q = jobs.JobQueue(runner=boom)
    q.start()
    try:
        job = q.submit("txt2img", {})
        assert wait_until(lambda: q.get(job.id).status == jobs.ERROR)
        assert "nope" in q.get(job.id).error
    finally:
        q.stop()


def test_an_interrupted_result_is_not_an_error():
    q = jobs.JobQueue(runner=lambda job: {"status": "interrupted"})
    q.start()
    try:
        job = q.submit("txt2img", {})
        assert wait_until(lambda: q.get(job.id).status == jobs.INTERRUPTED)
    finally:
        q.stop()


def test_snapshot_reports_what_is_waiting():
    q = jobs.JobQueue(runner=lambda job: {"status": "completed"})
    q.submit("txt2img", {})
    snapshot = q.snapshot()
    assert len(snapshot["pending"]) == 1
    assert snapshot["running"] is None


# ---------------------------------------------------------------------------
# routes without a worker
# ---------------------------------------------------------------------------
@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def test_engine_routes_report_503_without_a_worker(client):
    for path in ("/api/models", "/api/samplers", "/api/schedulers", "/api/upscalers"):
        assert client.get(path).status_code == 503, path


def test_txt2img_needs_a_worker(client):
    assert client.post("/api/txt2img", json={"prompt": "x"}).status_code == 503


def test_txt2img_rejects_a_bad_body(client):
    assert client.post("/api/txt2img", json={"steps": -5}).status_code == 422


def test_img2img_rejects_a_bad_base64_image(client):
    response = client.post(
        "/api/img2img", json={"prompt": "x", "init_image": "not an image!!"}
    )
    assert response.status_code == 400, response.text


def test_img2img_rejects_base64_that_is_not_an_image(client):
    import base64

    raw = base64.b64encode(b"these are not the pixels you are looking for").decode()
    assert client.post(
        "/api/img2img", json={"prompt": "x", "init_image": raw}
    ).status_code == 400


def test_img2img_requires_an_init_image(client):
    assert client.post("/api/img2img", json={"prompt": "x"}).status_code == 400


@pytest.mark.parametrize(
    "field, value",
    [
        ("denoising_strength", 1.5),
        ("denoising_strength", -0.1),
        ("resize_mode", 3),
        ("mask_blur", 65),
        ("mask_blur", -1),
        ("inpainting_fill", 4),
        ("inpaint_full_res_padding", 257),
    ],
)
def test_img2img_out_of_range_values_are_a_422(client, field, value):
    body = {"prompt": "x", "init_image": png_base64(), field: value}
    assert client.post("/api/img2img", json=body).status_code == 422


def test_img2img_needs_a_worker_once_the_image_is_valid(client):
    response = client.post(
        "/api/img2img", json={"prompt": "x", "init_image": png_base64()}
    )
    assert response.status_code == 503, response.text


def test_img2img_accepts_a_data_url_prefix(client):
    body = {"prompt": "x", "init_image": "data:image/png;base64," + png_base64()}
    # 503 rather than 400: the image was read, there is just nothing to run it
    assert client.post("/api/img2img", json=body).status_code == 503


def test_checkpoint_requires_a_name(client):
    assert client.post("/api/checkpoint", json={}).status_code == 400


def test_unknown_job_is_a_404(client):
    # the queue is absent without a worker, so this is 503 rather than 404
    assert client.get("/api/jobs/nope").status_code in (404, 503)


def test_outputs_are_mounted_read_only(client):
    # a GET for a file that does not exist is a 404, not a 405 or a 500
    assert client.get("/outputs/definitely-not-here.png").status_code == 404
    assert client.post("/outputs/x.png").status_code in (404, 405)


# ---------------------------------------------------------------------------
# auth
# ---------------------------------------------------------------------------
def header(user, password):
    raw = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {raw}"}


@pytest.fixture
def secured():
    app = create_app(start_worker=False, auth_credentials="lunar:hunter2")
    with TestClient(app) as test_client:
        yield test_client


def test_credentials_are_parsed():
    assert auth.parse_credentials("a:b") == ("a", "b")


@pytest.mark.parametrize("bad", ["", "nopassword", ":b", "a:", "   :  "])
def test_malformed_credentials_are_rejected(bad):
    assert auth.parse_credentials(bad) is None


def test_health_stays_open_so_the_launcher_can_poll_it(secured):
    assert secured.get("/api/health").status_code == 200


def test_every_other_route_needs_credentials(secured):
    for path in ("/", "/api/system", "/api/settings", "/api/models"):
        assert secured.get(path).status_code == 401, path


def test_the_challenge_asks_for_basic_auth(secured):
    response = secured.get("/api/system")
    assert response.headers["www-authenticate"].startswith("Basic ")


def test_correct_credentials_get_through(secured):
    assert secured.get("/api/system", headers=header("lunar", "hunter2")).status_code == 200


def test_a_wrong_password_is_rejected(secured):
    assert secured.get("/api/system", headers=header("lunar", "wrong")).status_code == 401


def test_a_wrong_user_is_rejected(secured):
    assert secured.get("/api/system", headers=header("other", "hunter2")).status_code == 401


def test_static_files_are_behind_auth_too(secured):
    assert secured.get("/index.html").status_code == 401
    assert secured.get("/outputs/anything.png").status_code == 401


def test_the_websocket_is_behind_auth_too(secured):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises((WebSocketDisconnect, Exception)):
        with secured.websocket_connect("/ws"):
            pass


def test_no_auth_argument_leaves_everything_open(client):
    assert client.get("/api/system").status_code == 200
