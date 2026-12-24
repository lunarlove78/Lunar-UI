"""The trainer mounted in Lunar's server. Jobs here are plain Python sleeps."""

from __future__ import annotations

import sys
import time

import pytest
from fastapi.testclient import TestClient

from lunar.server.app import create_app
from trainer.app import runner as runner_module
from trainer.app.paths import clean_env
from trainer.app.runner import RUNNER, Job


def wait_for(check, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A job that sleeps. The runner's cwd is sd-scripts, which may be absent."""
    (tmp_path / "sd-scripts").mkdir()
    monkeypatch.setattr(runner_module, "ROOT", tmp_path)

    def make(kind="train", seconds=60):
        return Job(
            name="test-job", mode="sdxl_lora", kind=kind,
            run_dir=str(tmp_path / "run"),
            command=[sys.executable, "-c", f"import time; time.sleep({seconds})"],
        )

    yield make
    RUNNER.stop()
    assert wait_for(lambda: RUNNER.status()["active"] is None)
    RUNNER.before_start = None


@pytest.fixture
def client():
    app = create_app(start_worker=False)
    app.state.training.set_port(7860)
    with TestClient(app, base_url="http://127.0.0.1:7860", client=("127.0.0.1", 5000)) as c:
        yield c


@pytest.fixture
def live():
    """The whole app with a real worker process."""
    app = create_app()
    app.state.training.set_port(7860)
    with TestClient(app, base_url="http://127.0.0.1:7860", client=("127.0.0.1", 5000)) as c:
        yield c


def test_the_page_and_its_api_are_served_under_train(client):
    page = client.get("/train/")
    assert page.status_code == 200 and 'id="startBtn"' in page.text
    assert client.get("/train/app.js").status_code == 200
    assert client.get("/train/api/modes").json()["modes"]
    assert client.get("/train/api/presets?mode=sdxl_lora").json()["presets"]
    # and it has not shadowed Lunar's own routes of the same name
    assert "overrides" in client.get("/api/settings").json()


def test_the_trainer_keeps_its_loopback_rule(client):
    assert client.get("/train/api/modes", headers={"host": "evil.example"}).status_code == 403
    assert (
        client.post("/train/api/unload", headers={"origin": "http://evil.example"}).status_code
        == 403
    )


def test_system_reports_the_run_and_unload_ends_it(client, job):
    assert client.get("/api/system").json()["training"]["active"] is False
    assert client.post("/train/api/unload").json()["stopped"] is False
    RUNNER.enqueue(job())
    assert client.get("/api/system").json()["training"]["active"] is True
    assert client.post("/train/api/unload").json()["stopped"] is True
    assert wait_for(lambda: not client.get("/api/system").json()["training"]["active"])
    assert RUNNER.history[-1].state == "stopped"


def test_a_restart_is_refused_while_a_run_is_going(client, job):
    client.app.state.server = type("Server", (), {"should_exit": False})()
    RUNNER.enqueue(job())
    answer = client.post("/api/restart").json()
    assert answer["ok"] is False and answer["training"] is True
    assert client.app.state.server.should_exit is False


def test_event_streams_end_when_the_server_is_closing(client):
    # one that stays open holds a restart up, then dies with a traceback
    training = client.app.state.training
    training.set_closing(lambda: True)
    try:
        assert client.get("/train/api/events").text.startswith("retry:")
    finally:
        training.set_closing(lambda: False)


def test_shutting_down_ends_the_run(job):
    app = create_app(start_worker=False)
    with TestClient(app):
        RUNNER.enqueue(job())
        assert wait_for(lambda: RUNNER._proc is not None)
        process = RUNNER._proc
    assert process.poll() is not None
    assert RUNNER.status()["active"] is None


def test_stop_while_room_is_being_made_never_spawns(job):
    entered = []

    def slow(_job):
        entered.append(1)
        time.sleep(0.5)

    RUNNER.before_start = slow
    RUNNER.enqueue(job())
    assert wait_for(lambda: entered)
    assert RUNNER.stop()["stopped"] is True
    assert wait_for(lambda: RUNNER.status()["active"] is None)
    assert RUNNER.history[-1].state == "stopped"
    assert RUNNER.history[-1].exit_code is None


def test_training_does_not_inherit_lunars_environment(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")
    monkeypatch.setenv("HF_HUB_CACHE", "somewhere")
    env = clean_env()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env and "HF_HUB_CACHE" not in env
    assert "trainer" in env["TMP"]
    assert "PATH" in {key.upper() for key in env}


# -- with a worker ----------------------------------------------------------
def test_a_run_clears_the_generation_models_off_the_card_first(live, job):
    worker = live.app.state.worker
    live.post("/api/debug/job", json={"steps": 1, "sleep": 0})
    assert worker.holding == {"gen"}
    RUNNER.enqueue(job())
    assert wait_for(lambda: RUNNER._proc is not None)
    assert worker.holding == set()


def test_a_tool_does_not_unload_anything(live, job):
    worker = live.app.state.worker
    live.post("/api/debug/job", json={"steps": 1, "sleep": 0})
    RUNNER.enqueue(job(kind="tool"))
    assert wait_for(lambda: RUNNER._proc is not None)
    assert worker.holding == {"gen"}


def test_unload_by_scope(live):
    worker = live.app.state.worker
    live.post("/api/debug/job", json={"steps": 1, "sleep": 0})
    assert live.post("/api/unload?scope=tagger").json()["result"]["unloaded"] == 0
    assert worker.holding == {"gen"}
    assert live.post("/api/unload?scope=gen").status_code == 200
    assert worker.holding == set()
    assert live.post("/api/unload?scope=nonsense").status_code == 422


def test_unload_by_scope_is_refused_while_a_job_runs(live):
    live.post("/api/debug/job", json={"steps": 40, "sleep": 0.05, "wait": False})
    assert live.post("/api/unload?scope=gen").status_code == 409
    assert live.post("/api/stop_unload").json()["ok"] is True
    assert live.app.state.worker.busy_scopes() == set()
