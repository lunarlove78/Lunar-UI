"""The REST surface, with the worker stubbed out so these stay fast."""

import pytest
from fastapi.testclient import TestClient

from lunar.server.app import create_app


@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["phase"] == 1
    assert body["version"]


def test_system(client):
    body = client.get("/api/system").json()
    assert "worker" in body and "gpu" in body and "host" in body
    assert body["worker"]["state"] == "dead"  # no worker in this app
    assert body["root"]
    assert body["platform"]["python"]


def test_settings_roundtrip(client, tmp_path, monkeypatch):
    import yaml

    from lunar.core import settings as settings_module

    defaults = tmp_path / "defaults.yaml"
    user = tmp_path / "user.yaml"
    defaults.write_text(yaml.safe_dump({"server": {"port": 7860}}), encoding="utf-8")
    monkeypatch.setattr(
        settings_module,
        "_settings",
        settings_module.Settings(defaults_file=defaults, user_file=user),
    )

    assert client.get("/api/settings").json()["settings"]["server"]["port"] == 7860

    posted = client.post("/api/settings", json={"server.port": 7999})
    assert posted.status_code == 200
    assert posted.json()["overrides"] == {"server": {"port": 7999}}
    assert client.get("/api/settings").json()["settings"]["server"]["port"] == 7999
    assert yaml.safe_load(user.read_text(encoding="utf-8")) == {
        "server": {"port": 7999}
    }


def test_settings_rejects_empty_payload(client):
    assert client.post("/api/settings", json={}).status_code == 400


def test_gpu_and_host_stats_are_shaped_correctly():
    from lunar.server.api import gpu_stats, host_stats

    gpu = gpu_stats()
    assert "available" in gpu
    if gpu["available"]:
        assert gpu["vram_total"] > 0
        assert 0 <= gpu["vram_used"] <= gpu["vram_total"]
        assert gpu["name"]

    host = host_stats()
    assert host["ram_total"] > 0


def test_gpu_endpoints_need_a_worker(client):
    for route in ("/api/interrupt", "/api/unload", "/api/stop_unload"):
        assert client.post(route).status_code == 503
    assert client.post("/api/debug/job", json={}).status_code == 503


def test_index_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Lunar" in response.text


def test_hashed_assets_are_cached_forever_but_index_is_not(tmp_path, monkeypatch):
    from lunar.core import paths

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>Lunar</html>", encoding="utf-8")
    (dist / "assets" / "app-abc123.js").write_text("console.log(1)", encoding="utf-8")
    monkeypatch.setattr(paths, "WEB_DIST", dist)

    with TestClient(create_app(start_worker=False)) as test_client:
        asset = test_client.get("/assets/app-abc123.js")
        assert asset.status_code == 200
        assert asset.headers["cache-control"] == (
            "public, max-age=31536000, immutable"
        )
        assert test_client.get("/").headers["cache-control"] == "no-cache"
        assert test_client.get("/index.html").headers["cache-control"] == "no-cache"


def test_websocket_sends_initial_state(client):
    with client.websocket_connect("/ws") as socket:
        first = socket.receive_json()
        assert first["type"] == "worker_state"


# ---------------------------------------------------------------------------
# the cached worker VRAM numbers (no GPU: the worker is a stub)
# ---------------------------------------------------------------------------
GB = 1024**3
STALE_VRAM = {
    "available": True,
    "reserved": 19 * GB,
    "peak_reserved": 20 * GB,
    "cap": 24 * GB,
}
FRESH_VRAM = {"available": True, "reserved": 0, "peak_reserved": 0, "cap": 24 * GB}


class FakeWorker:
    """Just enough of WorkerClient for the two unload routes."""

    def __init__(self, path="soft", vram=FRESH_VRAM):
        from lunar.server.worker_client import WorkerState

        self.state = WorkerState.IDLE
        self.path = path
        self.vram = vram

    def status(self):
        return {"state": self.state.value, "alive": True}

    def stop(self, timeout=5.0):  # called by the app's shutdown
        return None

    def unload(self):
        return {"unloaded": 1, "vram": self.vram}

    def stop_unload(self):
        if self.path == "hard":
            return {"path": "hard", "reason": "no ack within timeout"}
        return {"path": "soft", "result": self.unload()}


def worker_reserved(client):
    return client.get("/api/system").json()["gpu"]


def test_unload_refreshes_the_cached_worker_vram(client):
    client.app.state.worker = FakeWorker()
    client.app.state.vram = dict(STALE_VRAM)
    assert worker_reserved(client)["worker_reserved"] == 19 * GB

    assert client.post("/api/unload").status_code == 200

    gpu = worker_reserved(client)
    assert gpu["worker_reserved"] == 0
    assert gpu["worker_peak"] == 0


def test_stop_unload_refreshes_the_cached_worker_vram(client):
    client.app.state.worker = FakeWorker()
    client.app.state.vram = dict(STALE_VRAM)

    assert client.post("/api/stop_unload").json()["path"] == "soft"
    assert worker_reserved(client)["worker_reserved"] == 0


def test_a_hard_stop_unload_drops_the_numbers_of_the_dead_process(client):
    client.app.state.worker = FakeWorker(path="hard")
    client.app.state.vram = dict(STALE_VRAM)

    assert client.post("/api/stop_unload").json()["path"] == "hard"
    assert worker_reserved(client)["worker_reserved"] is None
