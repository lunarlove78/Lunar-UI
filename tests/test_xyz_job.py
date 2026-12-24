"""The X/Y/Z job: the worker's cell loop, and the route that queues it.

No GPU and no worker process: the per-cell generate is a stub that hands back
a small PIL image, and the grids are captured instead of written to disk.
"""

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lunar.engine import output
from lunar.server import jobs
from lunar.server.app import create_app
from lunar.worker import main as worker_main


class FakeInterrupt:
    """Stands in for the worker's multiprocessing.Event."""

    def __init__(self, after: int | None = None) -> None:
        self.after = after
        self.calls = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.after is not None and self.calls > self.after


@pytest.fixture
def saved(monkeypatch):
    """Capture grid saves rather than writing PNGs into outputs/."""
    written: list[dict] = []

    def fake_save(image, infotext, seed, kind="txt2img", jpeg=False):
        suffix = "jpg" if jpeg else "png"
        record = {
            "image": image,
            "infotext": infotext,
            "seed": seed,
            "kind": kind,
            "jpeg": jpeg,
            "path": f"outputs/{kind}/{len(written):05d}.{suffix}",
            "relative": f"outputs/{kind}/{len(written):05d}.{suffix}",
            "url": f"/outputs/{kind}/{len(written):05d}.{suffix}",
            "name": f"{len(written):05d}.{suffix}",
        }
        written.append(record)
        return {k: v for k, v in record.items() if k not in ("image", "jpeg")}

    monkeypatch.setattr(output, "save_image", fake_save)
    return written


def run(
    axes,
    options=None,
    request=None,
    mode="txt2img",
    interrupt=None,
    fail_at=None,
):
    """Drive the worker loop with a stub generate. Returns (result, events)."""
    events: list[dict] = []
    seen: list[dict] = []

    def run_cell(params):
        seen.append(dict(params))
        if fail_at is not None and len(seen) == fail_at:
            return {"status": "error", "error": "boom", "images": [], "_pil": []}
        index = len(seen)
        return {
            "status": "completed",
            "images": [
                {
                    "path": f"cell{index}.png",
                    "relative": f"cell{index}.png",
                    "url": f"/cell{index}.png",
                    "name": f"cell{index}.png",
                }
            ],
            "infotexts": [f"Steps: {params['steps']}, Seed: {index}"],
            "seeds": [index],
            "_pil": [Image.new("RGB", (32, 32), (10 * index % 255, 80, 120))],
        }

    result = worker_main.run_xyz(
        events.append,
        interrupt,
        run_cell,
        ctx={},
        job_id="plot",
        mode=mode,
        request=request or {"prompt": "a cat", "steps": 20, "seed": 5},
        options=options,
        **axes,
    )
    result["_seen"] = seen
    return result, events


# ---------------------------------------------------------------------------
# the cell loop
# ---------------------------------------------------------------------------
def test_every_cell_runs_and_the_grid_comes_first(saved):
    result, events = run({"x": {"type": "steps", "values": "10, 20"}})

    assert result["status"] == "completed"
    assert result["cells"] == 2 and result["cells_done"] == 2
    assert result["grid_count"] == 1
    assert len(result["images"]) == 3
    assert result["images"][0]["kind"] == "txt2img-grids"
    assert [i["name"] for i in result["images"][1:]] == ["cell1.png", "cell2.png"]
    assert len(result["infotexts"]) == len(result["images"]) == len(result["seeds"])


def test_progress_is_announced_before_each_cell(saved):
    _, events = run({"x": {"type": "steps", "values": "10, 20, 30"}})
    progress = [e for e in events if e["type"] == "xyz_progress"]
    assert [e["cell"] for e in progress] == [1, 2, 3]
    assert {e["cells"] for e in progress} == {3}
    assert {e["job_id"] for e in progress} == {"plot"}


def test_the_job_ends_with_one_job_end_carrying_every_image(saved):
    result, events = run({"x": {"type": "steps", "values": "10, 20"}})
    ends = [e for e in events if e["type"] == "job_end"]
    assert len(ends) == 1
    assert ends[0]["status"] == "completed"
    assert len(ends[0]["images"]) == len(result["images"])


def test_each_cell_is_a_single_image(saved):
    result, _ = run({"x": {"type": "steps", "values": "10, 20"}})
    for params in result["_seen"]:
        assert params["batch_count"] == 1 and params["batch_size"] == 1
        assert params["job_id"] == "plot"


def test_the_grid_infotext_names_the_script(saved):
    run({"x": {"type": "steps", "values": "10, 20"}})
    text = saved[0]["infotext"]
    assert text.startswith("Steps: 10, Seed: 1")
    assert 'Script: X/Y/Z plot, X Type: Steps, X Values: "10, 20"' in text


def test_the_grid_takes_the_first_cell_s_seed(saved):
    result, _ = run({"x": {"type": "steps", "values": "10, 20"}})
    assert result["seeds"][0] == 1


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------
def test_unsaved_cells_are_left_out_of_the_result(saved):
    result, _ = run(
        {"x": {"type": "steps", "values": "10, 20"}},
        options={"save_cells": False},
    )
    assert result["grid_count"] == len(result["images"]) == 1
    assert all(params["save"] is False for params in result["_seen"])


def test_saved_cells_ask_the_pipeline_to_write_them(saved):
    result, _ = run({"x": {"type": "steps", "values": "10"}})
    assert all(params["save"] is True for params in result["_seen"])


def test_subgrids_are_returned_when_asked_for(saved):
    result, _ = run(
        {
            "x": {"type": "steps", "values": "10, 20"},
            "z": {"type": "clip_skip", "values": "1, 2"},
        },
        options={"include_subgrids": True},
    )
    # the joined grid plus one sub-grid per Z value
    assert result["grid_count"] == 3
    assert len(result["images"]) == 3 + 4


def test_subgrids_are_skipped_when_z_has_one_value(saved):
    result, _ = run(
        {"x": {"type": "steps", "values": "10, 20"}},
        options={"include_subgrids": True},
    )
    assert result["grid_count"] == 1


def test_img2img_grids_go_to_their_own_folder(saved):
    run(
        {"x": {"type": "denoising_strength", "values": "0.3, 0.6"}},
        mode="img2img",
        request={"prompt": "x", "steps": 20, "seed": 1, "init_image": "zzz"},
    )
    assert saved[0]["kind"] == "img2img-grids"


def test_grids_are_saved_as_jpeg(saved):
    result, _ = run(
        {
            "x": {"type": "steps", "values": "10, 20"},
            "z": {"type": "cfg_scale", "values": "6, 7"},
        },
        options={"include_subgrids": True},
    )
    assert saved and all(record["jpeg"] is True for record in saved)
    assert all(record["name"].endswith(".jpg") for record in saved)
    grids = result["images"][: result["grid_count"]]
    assert all(entry["name"].endswith(".jpg") for entry in grids)
    # the cells themselves are untouched by this and stay PNGs
    cells = result["images"][result["grid_count"] :]
    assert cells and all(not entry["name"].endswith(".jpg") for entry in cells)


# ---------------------------------------------------------------------------
# stopping early
# ---------------------------------------------------------------------------
def test_an_interrupt_still_produces_a_grid_of_what_finished(saved):
    result, events = run(
        {"x": {"type": "steps", "values": "10, 20, 30, 40"}},
        interrupt=FakeInterrupt(after=2),
    )
    assert result["status"] == "interrupted"
    assert result["cells_done"] == 2
    assert result["grid_count"] == 1
    assert len(saved) == 1
    assert len(result["images"]) == 1 + 2
    assert [e["cell"] for e in events if e["type"] == "xyz_progress"] == [1, 2]


def test_a_cell_that_reports_an_interrupt_stops_the_plot(saved):
    def stopper(params):
        return {"status": "interrupted", "images": [], "infotexts": [], "_pil": []}

    result = worker_main.run_xyz(
        lambda event: None,
        None,
        stopper,
        ctx={},
        job_id="plot",
        mode="txt2img",
        request={"prompt": "x", "steps": 20, "seed": 1},
        x={"type": "steps", "values": "10, 20, 30"},
    )
    assert result["status"] == "interrupted"
    assert result["cells_done"] == 0


def test_a_failed_cell_ends_the_job_with_an_error(saved):
    result, _ = run({"x": {"type": "steps", "values": "10, 20, 30"}}, fail_at=2)
    assert result["status"] == "error"
    assert result["error"] == "boom"
    assert result["grid_count"] == 0
    assert saved == []


def test_a_bad_axis_is_raised_not_swallowed(saved):
    from lunar.engine import xyz

    with pytest.raises(xyz.AxisError):
        run({"x": {"type": "steps", "values": "nonsense"}})


# ---------------------------------------------------------------------------
# the route
# ---------------------------------------------------------------------------
@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


class StandInWorker:
    """Enough of a worker for the route: present, and no model lists."""

    def call(self, *args, **kwargs):
        raise RuntimeError("no engine in this test")

    def stop(self, *args, **kwargs):
        return None


def queued(client, limit=8, prefill=0):
    """Give the app a queue nothing drains, and a stand-in worker."""
    queue = jobs.JobQueue(runner=lambda job: {"status": "completed"}, limit=limit)
    for _ in range(prefill):
        queue.submit("txt2img", {})
    client.app.state.jobs = queue
    client.app.state.worker = StandInWorker()
    return queue


def body(**extra):
    payload = {
        "mode": "txt2img",
        "request": {"prompt": "a cat", "steps": 20},
        "x": {"type": "steps", "values": "10, 20"},
        "y": {"type": "none", "values": ""},
        "z": {"type": "none", "values": ""},
        "options": {
            "draw_legend": True,
            "keep_random_seeds": False,
            "save_cells": True,
            "include_subgrids": False,
        },
    }
    payload.update(extra)
    return payload


def test_a_plot_is_queued_and_reports_its_cell_count(client):
    queued(client)
    response = client.post("/api/xyz", json=body())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ok"] is True and data["cells"] == 2
    assert data["job"]["kind"] == "xyz"


def test_the_queued_params_carry_the_axes_verbatim(client):
    queue = queued(client)
    response = client.post("/api/xyz", json=body())
    job = queue.get(response.json()["job_id"])
    assert job.params["x"] == {"type": "steps", "values": "10, 20"}
    assert job.params["mode"] == "txt2img"
    assert job.params["request"]["prompt"] == "a cat"


def test_a_plot_needs_a_worker(client):
    assert client.post("/api/xyz", json=body()).status_code == 503


@pytest.mark.parametrize(
    "axis",
    [
        {"type": "steps", "values": "nonsense"},
        {"type": "steps", "values": ""},
        {"type": "not_an_axis", "values": "1"},
        {"type": "denoising_strength", "values": "0.5"},
    ],
)
def test_a_bad_axis_is_a_422_that_says_which_one(client, axis):
    queued(client)
    response = client.post("/api/xyz", json=body(x=axis))
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["axis"] == "x"
    assert isinstance(detail["error"], str) and detail["error"]


def test_the_same_axis_twice_is_a_422(client):
    queued(client)
    response = client.post(
        "/api/xyz",
        json=body(
            x={"type": "steps", "values": "10"}, y={"type": "steps", "values": "20"}
        ),
    )
    assert response.status_code == 422
    assert response.json()["detail"]["axis"] == "y"


def test_going_over_the_cap_is_a_422_with_no_axis_named(client):
    queued(client)
    response = client.post(
        "/api/xyz",
        json=body(
            x={"type": "steps", "values": "1-21"},
            y={"type": "cfg_scale", "values": "1-21"},
        ),
    )
    assert response.status_code == 422
    assert response.json()["detail"]["axis"] is None


def test_a_bad_inner_request_is_a_422(client):
    queued(client)
    response = client.post("/api/xyz", json=body(request={"steps": -5}))
    assert response.status_code == 422
    assert response.json()["detail"]["axis"] is None


def test_an_unknown_mode_is_a_422(client):
    queued(client)
    assert client.post("/api/xyz", json=body(mode="inpaint")).status_code == 422


def test_img2img_needs_a_readable_init_image(client):
    queued(client)
    payload = body(
        mode="img2img",
        request={"prompt": "x", "init_image": "not an image!!"},
        x={"type": "denoising_strength", "values": "0.3, 0.6"},
    )
    assert client.post("/api/xyz", json=payload).status_code == 400


def test_a_full_queue_is_a_429(client):
    queued(client, limit=1, prefill=1)
    assert client.post("/api/xyz", json=body()).status_code == 429


def test_a_lora_weight_axis_without_a_prompt_sr_axis_is_a_422(client):
    queued(client)
    response = client.post(
        "/api/xyz",
        json=body(x={"type": "lora_weight", "values": "0.4, 0.7"}),
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["axis"] == "x"
    assert detail["error"] == (
        "LoRA weight needs a LoRA axis or a Prompt S/R axis with <lora:...> tags; "
        "for the LoRA tab's LoRAs use LoRA weight (tab)"
    )


def test_a_lora_weight_plot_is_queued(client):
    queued(client)
    response = client.post(
        "/api/xyz",
        json=body(
            request={"prompt": "a cat <lora:style one:0.8>", "steps": 20},
            x={
                "type": "prompt_sr",
                "values": "<lora:style one:0.8>, <lora:style two:0.8>",
            },
            y={"type": "lora_weight", "values": "0.4, 0.7"},
        ),
    )
    assert response.status_code == 200
    assert response.json()["cells"] == 4


@pytest.fixture
def installed(monkeypatch):
    """The LoRA names the route hands the axis, without touching the disk."""
    from lunar.server import api

    names = ["style/one.safetensors", "two.safetensors"]
    monkeypatch.setattr(api, "_lora_names", lambda: list(names))
    return names


def test_a_lora_plot_is_queued(client, installed):
    queued(client)
    response = client.post(
        "/api/xyz",
        json=body(x={"type": "lora", "values": "one, two, None"}),
    )
    assert response.status_code == 200, response.text
    assert response.json()["cells"] == 3


def test_a_lora_the_install_does_not_have_is_a_422(client, installed):
    queued(client)
    response = client.post(
        "/api/xyz",
        json=body(x={"type": "lora", "values": "one, missing"}),
    )
    assert response.status_code == 422
    assert response.json()["detail"]["axis"] == "x"


def test_a_lora_weight_axis_is_happy_beside_a_lora_axis(client, installed):
    queued(client)
    response = client.post(
        "/api/xyz",
        json=body(
            x={"type": "lora", "values": "one, two"},
            y={"type": "lora_weight", "values": "0.4, 0.7"},
        ),
    )
    assert response.status_code == 200, response.text
    assert response.json()["cells"] == 4
