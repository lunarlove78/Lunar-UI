"""LoRA default weights: the store and its two routes.

``config`` is pointed at a tmp folder, so nothing here reads or writes the real
``config/lora-defaults.json``.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.server import lora_defaults
from lunar.server.app import create_app


@pytest.fixture
def config(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    monkeypatch.setattr(paths, "CONFIG_DIR", folder)
    return folder


def test_nothing_stored_reads_as_empty(config):
    assert lora_defaults.read() == {}


def test_a_broken_file_reads_as_empty(config):
    (config / "lora-defaults.json").write_text("{not json", encoding="utf-8")
    assert lora_defaults.read() == {}


def test_the_key_is_the_folded_stem(config):
    lora_defaults.set_default("style/Foo.safetensors", 0.7)
    assert lora_defaults.read() == {"foo": 0.7}
    # another spelling of the same file overwrites rather than adds
    lora_defaults.set_default("FOO", 0.9)
    assert lora_defaults.read() == {"foo": 0.9}


def test_a_null_weight_removes_the_default(config):
    lora_defaults.set_default("foo", 0.7)
    lora_defaults.set_default("bar", 1.2)
    items = lora_defaults.set_default("Foo.pt", None)
    assert items == {"bar": 1.2}
    assert lora_defaults.read() == {"bar": 1.2}


def test_removing_what_is_not_there_is_fine(config):
    assert lora_defaults.set_default("nothing", None) == {}


@pytest.mark.parametrize("weight", ["1", True, float("nan"), 9, -9])
def test_a_bad_weight_is_refused(config, weight):
    with pytest.raises(ValueError):
        lora_defaults.set_default("foo", weight)
    assert lora_defaults.read() == {}


def test_a_nameless_lora_is_refused(config):
    with pytest.raises(ValueError):
        lora_defaults.set_default("  ", 1.0)


def test_bad_entries_in_the_file_are_dropped(config):
    (config / "lora-defaults.json").write_text(
        json.dumps({"defaults": {"ok": 0.5, "bad": "x", "huge": 99, "": 1}}), encoding="utf-8"
    )
    assert lora_defaults.read() == {"ok": 0.5}


def test_only_the_config_file_is_written(config):
    lora_defaults.set_default("foo", 0.7)
    assert sorted(path.name for path in config.iterdir()) == ["lora-defaults.json"]


def test_the_routes_round_trip(config):
    client = TestClient(create_app(start_worker=False))
    assert client.get("/api/lora-defaults").json() == {"defaults": {}}

    put = client.put("/api/lora-defaults", json={"name": "Style/Foo", "weight": 0.65})
    assert put.status_code == 200
    assert put.json()["defaults"] == {"foo": 0.65}
    assert client.get("/api/lora-defaults").json() == {"defaults": {"foo": 0.65}}

    cleared = client.put("/api/lora-defaults", json={"name": "foo", "weight": None})
    assert cleared.json()["defaults"] == {}

    bad = client.put("/api/lora-defaults", json={"name": "foo", "weight": 50})
    assert bad.status_code == 422
