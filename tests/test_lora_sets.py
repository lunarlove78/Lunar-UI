"""LoRA sets: the store and its three routes.

``config`` is pointed at a tmp folder, so nothing here reads or writes the real
``config/lora-sets.json``.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.server import lorasets
from lunar.server.app import create_app

ONE = [{"name": "style/ink.safetensors", "stem": "ink", "weight": 0.8, "activation": "ink style"}]
TWO = [
    {"name": "a.safetensors", "stem": "a", "weight": 1},
    {"name": "b.safetensors", "stem": "b", "weight": -0.5, "negative": ""},
]


@pytest.fixture
def config(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    monkeypatch.setattr(paths, "CONFIG_DIR", folder)
    return folder


def test_nothing_saved_reads_as_an_empty_list(config):
    assert lorasets.read() == []


def test_a_broken_file_reads_as_an_empty_list(config):
    (config / "lora-sets.json").write_text("{not json", encoding="utf-8")
    assert lorasets.read() == []


def test_saving_keeps_the_order_and_overwrites_by_name(config):
    lorasets.save("Ink", ONE)
    lorasets.save("Pair", TWO)
    items = lorasets.save("ink", TWO)
    assert [item["name"] for item in items] == ["ink", "Pair"]
    assert [lora["stem"] for lora in items[0]["loras"]] == ["a", "b"]
    assert lorasets.read() == items


def test_entries_are_kept_whole_and_blank_text_dropped(config):
    items = lorasets.save("Mix", ONE + TWO)
    first, _, last = items[0]["loras"]
    assert first == {"name": "style/ink.safetensors", "stem": "ink", "weight": 0.8, "activation": "ink style"}
    assert last == {"name": "b.safetensors", "stem": "b", "weight": -0.5}


@pytest.mark.parametrize(
    "loras",
    [
        [],
        "nope",
        [{"stem": "x", "weight": 1}],
        [{"name": "x", "weight": "heavy"}],
        [{"name": "x", "weight": True}],
        [{"name": "x", "weight": 9}],
    ],
)
def test_bad_sets_are_refused(config, loras):
    with pytest.raises(ValueError):
        lorasets.save("Bad", loras)


def test_deleting_a_missing_set_is_a_key_error(config):
    with pytest.raises(KeyError):
        lorasets.delete("ghost")


def test_routes_round_trip(config):
    with TestClient(create_app(start_worker=False)) as client:
        assert client.get("/api/lora-sets").json() == {"sets": []}
        saved = client.put("/api/lora-sets/My set", json={"loras": ONE})
        assert saved.status_code == 200
        assert saved.json()["sets"][0]["name"] == "My set"
        assert client.put("/api/lora-sets/Empty", json={"loras": []}).status_code == 422
        assert client.delete("/api/lora-sets/my set").json()["sets"] == []
        assert client.delete("/api/lora-sets/my set").status_code == 404
