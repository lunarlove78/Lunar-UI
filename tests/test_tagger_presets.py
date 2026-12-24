"""Saved Tagger presets: validation, the lenient reader, and the four routes."""

import pytest
from fastapi.testclient import TestClient

from lunar.core import paths, tagger_presets
from lunar.server.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A client whose settings singleton writes to a throwaway user.yaml."""
    from lunar.core import settings as settings_module

    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=tmp_path / "user.yaml"
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


SNAP = {
    "config": {"mode": "furry", "existing_txt": "merge", "merge_position": "prepend"},
    "drafts": {"replace": "cat => dog", "remove": "blur, jpeg artifacts"},
}


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def test_a_snapshot_is_a_whole_config_without_the_folder():
    out = tagger_presets.clean_snapshot(SNAP)
    assert out["config"]["mode"] == "furry"
    assert out["config"]["merge_position"] == "prepend"
    # Filled out by the model, so applying one preset cannot leave a half form.
    assert isinstance(out["config"]["anime"], dict)
    assert "input_dir" not in out["config"] and "output_dir" not in out["config"]


def test_the_four_boxes_are_always_four_strings():
    drafts = tagger_presets.clean_snapshot(SNAP)["drafts"]
    assert set(drafts) == set(tagger_presets.DRAFTS)
    assert drafts["replace"] == "cat => dog"
    assert drafts["prepend"] == ""


def test_a_config_that_cannot_run_is_refused():
    for bad in ({"mode": "explode"}, {"existing_txt": "nope"}, {"furry": {"threshold": 3}}):
        with pytest.raises(ValueError):
            tagger_presets.clean_snapshot({"config": bad})


@pytest.mark.parametrize("bad", [{"replace": 7}, {"remove": "x" * 9000}, "nope"])
def test_bad_boxes_are_refused(bad):
    with pytest.raises(ValueError):
        tagger_presets.clean_snapshot({"config": {}, "drafts": bad})


def test_the_reader_drops_anything_unreadable():
    stored = {
        "Good": {"config": {"mode": "anime"}, "drafts": {"remove": "blur", "junk": 1}},
        "No config": {"drafts": {}},
        7: {"config": {}},
        "  ": {"config": {}},
    }
    out = tagger_presets.user_presets(stored)
    assert set(out) == {"Good"}
    assert out["Good"]["drafts"] == {"remove": "blur"}
    assert tagger_presets.user_presets("nope") == {}


def test_a_default_that_is_not_a_preset_reads_as_nothing():
    presets = {"Good": {"config": {}, "drafts": {}}}
    assert tagger_presets.default_name("Good", presets) == "Good"
    assert tagger_presets.default_name("Gone", presets) is None
    assert tagger_presets.default_name(None) is None


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------
def test_a_fresh_install_has_no_presets(client):
    body = client.get("/api/tagger/presets").json()
    assert body == {"presets": {}, "default": None}


def test_save_then_read_one_back(client):
    written = client.put("/api/tagger/presets/Furry set", json=SNAP)
    assert written.status_code == 200
    body = client.get("/api/tagger/presets").json()
    assert set(body["presets"]) == {"Furry set"}
    assert body["presets"]["Furry set"]["config"]["mode"] == "furry"
    assert body["presets"]["Furry set"]["drafts"]["replace"] == "cat => dog"


def test_saving_the_same_name_overwrites_rather_than_adding(client):
    client.put("/api/tagger/presets/One", json=SNAP)
    other = {"config": {"mode": "anime"}, "drafts": {}}
    client.put("/api/tagger/presets/One", json=other)
    presets = client.get("/api/tagger/presets").json()["presets"]
    assert set(presets) == {"One"}
    assert presets["One"]["config"]["mode"] == "anime"


def test_the_tab_can_be_pointed_at_a_preset_and_back(client):
    client.put("/api/tagger/presets/One", json=SNAP)
    body = client.put("/api/tagger/presets-default", json={"name": "One"}).json()
    assert body["default"] == "One"
    assert client.get("/api/tagger/presets").json()["default"] == "One"
    assert client.put("/api/tagger/presets-default", json={"name": None}).json()["default"] is None


def test_a_default_that_is_not_a_preset_is_a_404(client):
    assert client.put("/api/tagger/presets-default", json={"name": "Gone"}).status_code == 404


def test_deleting_the_default_stops_the_tab_pointing_anywhere(client):
    client.put("/api/tagger/presets/One", json=SNAP)
    client.put("/api/tagger/presets-default", json={"name": "One"})
    body = client.delete("/api/tagger/presets/One").json()
    assert body["presets"] == {} and body["default"] is None


def test_deleting_one_that_is_not_there_is_a_404(client):
    assert client.delete("/api/tagger/presets/Gone").status_code == 404


def test_a_name_that_is_not_a_name_is_refused(client):
    assert client.put("/api/tagger/presets/%20%20", json=SNAP).status_code == 422
    long_name = "x" * (tagger_presets.MAX_NAME + 1)
    assert client.put(f"/api/tagger/presets/{long_name}", json=SNAP).status_code == 422


def test_a_config_that_cannot_run_is_refused_by_the_route(client):
    bad = {"config": {"mode": "explode"}, "drafts": {}}
    assert client.put("/api/tagger/presets/Bad", json=bad).status_code == 422


def test_an_old_furry_preset_keeps_todays_plain_threshold():
    out = tagger_presets.clean_snapshot({"config": {"mode": "furry", "furry": {"threshold": 0.3}}})
    furry = out["config"]["furry"]
    assert furry["threshold"] == 0.3
    assert furry["calibration"] == "threshold"
    assert furry["implications"] == "off"
    assert furry["exclude_categories"] == [] and furry["spaces"] is False
