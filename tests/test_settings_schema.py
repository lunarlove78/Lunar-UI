"""The Settings tab's schema, and the localhost-only open-folder route."""

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from lunar.core import paths, settings_schema
from lunar.core.settings import get_settings
from lunar.server.app import create_app


@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def flatten(data, prefix=""):
    """Every leaf key of a nested mapping, dotted."""
    out = []
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            out.extend(flatten(value, f"{dotted}."))
        else:
            out.append(dotted)
    return out


@pytest.fixture(scope="module")
def default_keys():
    data = yaml.safe_load(paths.DEFAULTS_FILE.read_text(encoding="utf-8"))
    return set(flatten(data))


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
def test_every_schema_key_exists_in_defaults(default_keys):
    missing = sorted(set(settings_schema.keys()) - default_keys)
    assert missing == []


def test_every_default_is_either_shown_or_explicitly_hidden(default_keys):
    unaccounted = sorted(
        default_keys - set(settings_schema.keys()) - settings_schema.NOT_USER_FACING
    )
    assert unaccounted == []


def test_keys_are_not_listed_twice():
    listed = settings_schema.keys()
    assert len(listed) == len(set(listed))


def test_the_new_phase_three_defaults_are_present(default_keys):
    assert {
        "ui.extra_networks_default_multiplier",
        "ui.show_hires_sampler",
        "ui.show_hires_prompts",
    } <= default_keys
    settings = get_settings()
    assert settings.get_float("ui.extra_networks_default_multiplier", 0.0) == 1.0
    assert settings.get_bool("ui.show_hires_sampler", True) is False
    assert settings.get_bool("ui.show_hires_prompts", True) is False


def test_every_item_is_shaped_for_the_ui():
    known_types = {"bool", "int", "float", "str", "choice", "path"}
    for item in settings_schema.ITEMS:
        assert set(item) <= {
            "key",
            "label",
            "section",
            "type",
            "choices",
            "min",
            "max",
            "step",
            "help",
            "restart",
        }
        assert item["label"] and item["key"]
        assert item["type"] in known_types
        if item["type"] == "choice":
            assert item["choices"], f"{item['key']} has no choices"
        if item["type"] in ("int", "float"):
            assert item["min"] <= item["max"]


def test_every_item_belongs_to_a_declared_section():
    section_ids = {section_id for section_id, _ in settings_schema.SECTIONS}
    assert {item["section"] for item in settings_schema.ITEMS} <= section_ids


def test_the_route_groups_items_by_section(client):
    body = client.get("/api/settings/schema").json()
    sections = body["sections"]
    assert [s["id"] for s in sections] == [
        s for s, _ in settings_schema.SECTIONS if any(
            item["section"] == s for item in settings_schema.ITEMS
        )
    ]
    flat = [item["key"] for section in sections for item in section["items"]]
    assert sorted(flat) == sorted(settings_schema.keys())
    assert all(section["label"] for section in sections)


# ---------------------------------------------------------------------------
# open_folder
# ---------------------------------------------------------------------------
def test_open_folder_is_refused_for_a_non_local_client(client):
    response = client.post(
        "/api/open_folder", json={}, headers={"host": "example.com"}
    )
    # TestClient's client host is "testclient", which is not localhost.
    assert response.status_code == 403


@pytest.fixture
def local_client(monkeypatch):
    """A client the open_folder route believes is on the same machine.

    ``_reveal`` is replaced, so nothing actually opens a window.
    """
    from lunar.server import api

    monkeypatch.setattr(api, "_is_local", lambda request: True)
    opened: list[tuple] = []
    monkeypatch.setattr(
        api, "_reveal", lambda path, select=None: opened.append((path, select))
    )
    with TestClient(create_app(start_worker=False)) as local:
        local.opened = opened  # type: ignore[attr-defined]
        yield local


def test_open_folder_refuses_a_path_outside_outputs(local_client):
    assert local_client.post(
        "/api/open_folder", json={"path": "../../etc"}
    ).status_code == 400
    assert local_client.opened == []


def test_open_folder_opens_the_outputs_root(local_client):
    from lunar.server import api

    body = local_client.post("/api/open_folder", json={}).json()
    assert body["ok"] is True
    opened = local_client.opened
    assert opened and str(opened[0][0]).startswith(str(api._outputs_root()))


@pytest.fixture
def day_folder():
    """A real, empty day folder under outputs, removed afterwards.

    The image browser started by ``create_app`` scans the real outputs root in
    a thread and opens what it finds, so a file can still be held for a moment
    when the test that wrote it ends. Removal retries rather than erroring.
    """
    import time

    from lunar.server import api

    day = api._outputs_root() / "260102"
    day.mkdir(parents=True, exist_ok=True)
    try:
        yield day
    finally:
        for attempt in range(20):
            try:
                for leftover in day.iterdir():
                    leftover.unlink()
                day.rmdir()
                break
            except OSError:
                time.sleep(0.1)
                if attempt == 19:  # pragma: no cover - a stuck handle
                    raise


def test_open_folder_accepts_a_path_relative_to_the_project_root(
    local_client, day_folder
):
    """The gallery has ``outputs/<day>``, not ``<day>``.

    Resolving that against the outputs folder would give ``outputs/outputs/...``
    and a 404, which is the bug this covers.
    """
    from lunar.core import paths

    day = day_folder
    relative = day.relative_to(paths.ROOT).as_posix()

    body = local_client.post("/api/open_folder", json={"path": relative})
    assert body.status_code == 200, body.text
    assert Path(body.json()["path"]) == day
    assert local_client.opened[0][0] == day


def test_open_folder_accepts_a_path_relative_to_the_outputs_folder(
    local_client, day_folder
):
    day = day_folder

    body = local_client.post("/api/open_folder", json={"path": "260102"})
    assert body.status_code == 200, body.text
    assert Path(body.json()["path"]) == day


def test_open_folder_given_a_file_opens_its_parent_and_selects_it(
    local_client, day_folder
):
    from lunar.core import paths

    day = day_folder
    image = day / "00001-1234.png"
    image.write_bytes(b"not really a png")
    relative = image.relative_to(paths.ROOT).as_posix()

    body = local_client.post("/api/open_folder", json={"path": relative}).json()
    assert Path(body["path"]) == day
    assert Path(body["selected"]) == image
    assert local_client.opened[0] == (day, image)


def test_the_default_folder_is_todays_date_folder_with_no_tab_below_it(monkeypatch):
    from datetime import date

    from lunar.server import api

    root = api._outputs_root()
    today = root / date.today().strftime("%y%m%d")
    monkeypatch.setattr(Path, "is_dir", lambda self: self == today)
    assert api._default_outputs_folder() == today


def test_the_default_folder_falls_back_to_the_root(monkeypatch):
    from lunar.server import api

    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    assert api._default_outputs_folder() == api._outputs_root()


def test_open_folder_rejects_an_absolute_path_outside_outputs(local_client):
    from lunar.core import paths

    outside = str(paths.ROOT / "config")
    assert local_client.post(
        "/api/open_folder", json={"path": outside}
    ).status_code == 400


# ---------------------------------------------------------------------------
# POST /api/settings/reset
# ---------------------------------------------------------------------------
@pytest.fixture
def reset_client(tmp_path, monkeypatch):
    """A client whose settings singleton writes to a throwaway user.yaml.

    The shipped ``defaults.yaml`` is used as-is, because the route only
    accepts keys the schema knows about.
    """
    from lunar.core import settings as settings_module

    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=tmp_path / "user.yaml"
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)
    with TestClient(create_app(start_worker=False)) as test_client:
        test_client.settings = replacement  # type: ignore[attr-defined]
        yield test_client


def test_reset_drops_the_override_and_restores_the_default(reset_client):
    settings = reset_client.settings
    settings.set("engine.steps", 55)
    assert settings.get("engine.steps") == 55

    body = reset_client.post(
        "/api/settings/reset", json={"keys": ["engine.steps"]}
    ).json()
    assert body["ok"] is True
    assert settings.get("engine.steps") == get_settings().defaults()["engine"]["steps"]
    assert "engine" not in body["overrides"]


def test_reset_prunes_the_now_empty_parent_from_user_yaml(reset_client, tmp_path):
    settings = reset_client.settings
    settings.set("ui.show_rescale_cfg", True)
    assert yaml.safe_load((tmp_path / "user.yaml").read_text(encoding="utf-8")) == {
        "ui": {"show_rescale_cfg": True}
    }

    reset_client.post("/api/settings/reset", json={"keys": ["ui.show_rescale_cfg"]})
    on_disk = yaml.safe_load((tmp_path / "user.yaml").read_text(encoding="utf-8"))
    assert on_disk in ({}, None), on_disk
    assert settings.overrides() == {}


def test_reset_reports_which_keys_need_a_restart(reset_client):
    settings = reset_client.settings
    settings.update({"server.port": 7999, "engine.steps": 33}, persist=True)

    body = reset_client.post(
        "/api/settings/reset", json={"keys": ["server.port", "engine.steps"]}
    ).json()
    assert body["restart"] == ["server.port"]


def test_reset_only_reports_a_restart_for_keys_that_were_overridden(reset_client):
    body = reset_client.post(
        "/api/settings/reset", json={"keys": ["server.port"]}
    ).json()
    assert body["restart"] == []


def test_reset_ignores_keys_the_schema_does_not_know(reset_client):
    settings = reset_client.settings
    settings.set("engine.steps", 41)
    body = reset_client.post(
        "/api/settings/reset",
        json={"keys": ["not.a.real.key", "engine.steps"]},
    )
    assert body.status_code == 200
    assert settings.get("engine.steps") != 41


def test_reset_with_no_keys_changes_nothing(reset_client):
    settings = reset_client.settings
    settings.set("engine.steps", 42)
    body = reset_client.post("/api/settings/reset", json={"keys": []}).json()
    assert body["overrides"] == {"engine": {"steps": 42}}
    assert settings.get("engine.steps") == 42


# ---------------------------------------------------------------------------
# themes
#
# A theme changes the background tint and nothing else. "dark" was the name of
# the only theme there used to be, so an old user.yaml must still read.
# ---------------------------------------------------------------------------
def test_the_theme_keys_are_hidden_from_the_generic_list():
    """The palette is edited by its own block, not by three generic rows."""
    listed = set(settings_schema.keys())
    for key in ("ui.theme", "ui.theme_colors", "ui.theme_presets"):
        assert key not in listed
        assert key in settings_schema.NOT_USER_FACING


def test_the_palette_keys_ship_in_defaults():
    """``flatten`` cannot see an empty mapping, so assert them by hand."""
    ui = yaml.safe_load(paths.DEFAULTS_FILE.read_text(encoding="utf-8"))["ui"]
    assert ui["theme_colors"] == {}
    assert ui["theme_presets"] == {}


def test_the_shipped_default_theme_is_a_legal_choice():
    shipped = get_settings().defaults()["ui"]["theme"]
    assert shipped == "lunar"
    assert shipped in settings_schema.THEMES
    assert shipped == settings_schema.DEFAULT_THEME


@pytest.mark.parametrize(
    "stored, expected",
    [
        ("lunar", "lunar"),
        ("warm", "warm"),
        ("blue", "blue"),
        ("violet", "violet"),
        ("dark", "warm"),
        ("Dark", "warm"),
        ("  BLUE  ", "blue"),
        ("dark-ish", "lunar"),
        ("", "lunar"),
        (None, "lunar"),
        (7, "lunar"),
    ],
)
def test_normalise_theme(stored, expected):
    assert settings_schema.normalise_theme(stored) == expected


def test_a_legacy_dark_config_reads_back_as_warm(reset_client):
    reset_client.settings.set("ui.theme", "dark")
    body = reset_client.get("/api/settings").json()
    assert body["settings"]["ui"]["theme"] == "warm"
    # The stored override is left alone; only what the UI is told is coerced.
    assert body["overrides"]["ui"]["theme"] == "dark"


def test_a_chosen_theme_reads_back_unchanged(reset_client):
    reset_client.settings.set("ui.theme", "violet")
    body = reset_client.get("/api/settings").json()
    assert body["settings"]["ui"]["theme"] == "violet"
