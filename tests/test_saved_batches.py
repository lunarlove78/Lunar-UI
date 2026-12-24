"""Batch persistence uses only a monkeypatched temporary config directory."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.server import savedbatches

ROW = {"prompt": "portrait\nwith details", "weight": 0.75, "seedCount": 2,
       "keepSeeds": True, "seeds": [0, 4294967295]}


@pytest.fixture(autouse=True)
def config(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    monkeypatch.setattr(paths, "CONFIG_DIR", folder)
    return folder


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(savedbatches.router)
    with TestClient(app) as connection:
        yield connection


def test_round_trip_overwrite_and_delete(client, config):
    assert client.get("/api/saved-batches").json() == {"sets": []}
    answer = client.post("/api/saved-batches", json={"name": "  Portrait   set ", "rows": [ROW]}).json()
    entry = answer["sets"][0]
    assert entry["name"] == "Portrait set"
    assert entry["rows"] == [ROW]
    assert entry["saved_at"]
    assert json.loads((config / "saved-batches.json").read_text(encoding="utf-8")) == answer
    assert not (config / "saved-batches.json.tmp").exists()
    client.post("/api/saved-batches", json={"name": "Other", "rows": [ROW]})
    changed = {**ROW, "prompt": "", "weight": -1, "keepSeeds": False, "seeds": []}
    answer = client.post("/api/saved-batches", json={"name": "portrait SET", "rows": [changed]}).json()
    assert [item["name"] for item in answer["sets"]] == ["portrait SET", "Other"]
    assert answer["sets"][0]["rows"] == [changed]
    assert client.get("/api/saved-batches").json() == answer
    assert client.post("/api/saved-batches/delete", json={"name": "PORTRAIT set"}).json()["sets"][0]["name"] == "Other"
    assert client.post("/api/saved-batches/delete", json={"name": "missing"}).status_code == 404


@pytest.mark.parametrize("patch", [
    {"seedCount": 0}, {"seedCount": 65}, {"seedCount": True},
    {"weight": 6}, {"weight": "1"}, {"keepSeeds": "yes"},
    {"seeds": [-1]}, {"seeds": [4294967296]}, {"seeds": [True]},
    {"prompt": "x" * 20001}, {"id": "not stored"},
])
def test_invalid_rows_do_not_write(client, config, patch):
    response = client.post("/api/saved-batches", json={"name": "bad", "rows": [{**ROW, **patch}]})
    assert response.status_code == 422
    assert not config.exists()


@pytest.mark.parametrize("body", [
    {"name": "  ", "rows": [ROW]}, {"name": "a" * 81, "rows": [ROW]},
    {"name": "a", "rows": []}, {"name": "a", "rows": [ROW] * 101},
])
def test_invalid_set(client, body):
    assert client.post("/api/saved-batches", json=body).status_code == 422


def test_corrupt_and_malformed_storage(config):
    config.mkdir()
    path = config / "saved-batches.json"
    for raw in ["not json", "[]", '{"sets": null}', '{"sets": [null, 2, {}, {"name": "bad"}]}']:
        path.write_text(raw, encoding="utf-8")
        assert savedbatches.read() == []


def test_count_cap_allows_overwrite(client, monkeypatch):
    monkeypatch.setattr(savedbatches, "MAX_SETS", 2)
    for name in ["a", "b"]:
        assert client.post("/api/saved-batches", json={"name": name, "rows": [ROW]}).status_code == 200
    assert client.post("/api/saved-batches", json={"name": "c", "rows": [ROW]}).status_code == 422
    assert client.post("/api/saved-batches", json={"name": "A", "rows": [ROW]}).status_code == 200


def test_concurrent_saves_preserve_every_set(config):
    def save(index):
        savedbatches.save_batches(savedbatches.SaveBody(name=f"set {index}", rows=[ROW]))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save, range(12)))
    assert len(savedbatches.read()) == 12
