"""Saved prompts: the store and its three routes.

``config`` is pointed at a tmp folder, so nothing here reads or writes the real
``config/saved-prompts.json``.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.server import prompts
from lunar.server.app import create_app


@pytest.fixture
def config(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    monkeypatch.setattr(paths, "CONFIG_DIR", folder)
    return folder


def test_nothing_saved_reads_as_an_empty_list(config):
    assert prompts.read() == []


def test_a_broken_file_reads_as_an_empty_list(config):
    (config / "saved-prompts.json").write_text("{not json", encoding="utf-8")
    assert prompts.read() == []


def test_saving_keeps_the_order_and_overwrites_by_name(config):
    prompts.save("Portrait", "1girl, solo")
    prompts.save("Landscape", "mountains, lake")
    items = prompts.save("portrait", "1girl, smile")
    assert [item["name"] for item in items] == ["portrait", "Landscape"]
    assert items[0]["text"] == "1girl, smile"
    on_disk = json.loads((config / "saved-prompts.json").read_text(encoding="utf-8"))
    assert on_disk["prompts"] == items


def test_a_name_and_a_text_are_required(config):
    with pytest.raises(ValueError):
        prompts.save("   ", "text")
    with pytest.raises(ValueError):
        prompts.save("name", "  \n ")


def test_the_count_is_capped(config, monkeypatch):
    monkeypatch.setattr(prompts, "MAX_PROMPTS", 2)
    prompts.save("a", "x")
    prompts.save("b", "x")
    with pytest.raises(ValueError):
        prompts.save("c", "x")
    # an overwrite is not a new entry
    prompts.save("a", "y")


def test_deleting(config):
    prompts.save("a", "x")
    prompts.save("b", "y")
    assert prompts.delete("A") == [{"name": "b", "text": "y"}]
    with pytest.raises(KeyError):
        prompts.delete("a")


def test_the_routes_round_trip(config):
    with TestClient(create_app(start_worker=False)) as client:
        assert client.get("/api/prompts").json() == {"prompts": []}
        body = client.put("/api/prompts/Night city", json={"text": "neon, rain"}).json()
        assert body["prompts"] == [{"name": "Night city", "text": "neon, rain"}]
        assert client.put("/api/prompts/Empty", json={"text": ""}).status_code == 422
        assert client.get("/api/prompts").json()["prompts"][0]["name"] == "Night city"
        assert client.delete("/api/prompts/Night city").json()["prompts"] == []
        assert client.delete("/api/prompts/Night city").status_code == 404
