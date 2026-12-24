"""Saved generation presets: validation, the lenient reader, and the routes."""

import pytest
from fastapi.testclient import TestClient

from lunar.core import gen_presets, paths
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
        test_client.settings = replacement  # type: ignore[attr-defined]
        yield test_client


SNAP = {"v": 1, "fields": {"prompt": "a cat", "steps": 20}}


def empty_sets(**overrides) -> dict[str, dict]:
    """A preset bucket per tab, whatever the tabs are, with these filled in."""
    return {tab: {} for tab in gen_presets.TABS} | overrides


def no_defaults(**overrides) -> dict[str, str | None]:
    """The same, for the "which preset does this tab start from" mapping."""
    return {tab: None for tab in gen_presets.TABS} | overrides


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tab", ["txt2img", "img2img", "inpaint", "  img2img  ", "  inpaint  "]
)
def test_clean_tab_accepts_every_generation_tab(tab):
    assert gen_presets.clean_tab(tab) == tab.strip()


def test_inpaint_owns_a_preset_set_of_its_own():
    """Inpaint is a main tab, so it keeps its own presets and its own default."""
    assert "inpaint" in gen_presets.TABS
    assert set(gen_presets.user_presets(None)) == set(gen_presets.TABS)
    assert set(gen_presets.defaults(None)) == set(gen_presets.TABS)


@pytest.mark.parametrize("tab", ["extras", "", None, 7, "TXT2IMG"])
def test_clean_tab_refuses_anything_else(tab):
    with pytest.raises(ValueError):
        gen_presets.clean_tab(tab)


def test_clean_name_trims_and_bounds():
    assert gen_presets.clean_name("  Portrait  ") == "Portrait"
    assert gen_presets.clean_name("x" * gen_presets.MAX_NAME)
    for bad in ("", "   ", "x" * (gen_presets.MAX_NAME + 1), None, 7):
        with pytest.raises(ValueError):
            gen_presets.clean_name(bad)


def test_clean_snapshot_accepts_a_json_object_and_copies_it():
    out = gen_presets.clean_snapshot(SNAP)
    assert out == SNAP
    assert out is not SNAP


@pytest.mark.parametrize("bad", ["a string", 7, None, ["a"], {1: "no"}])
def test_clean_snapshot_refuses_anything_that_is_not_an_object(bad):
    with pytest.raises(ValueError):
        gen_presets.clean_snapshot(bad)


def test_clean_snapshot_refuses_something_too_big():
    huge = {"prompt": "x" * (gen_presets.MAX_SNAPSHOT_BYTES + 1)}
    with pytest.raises(ValueError):
        gen_presets.clean_snapshot(huge)


# ---------------------------------------------------------------------------
# the lenient readers
# ---------------------------------------------------------------------------
def test_user_presets_is_total_over_the_tabs():
    assert gen_presets.user_presets(None) == empty_sets()
    assert gen_presets.user_presets("nonsense") == empty_sets()


def test_user_presets_drops_junk_and_keeps_the_rest():
    stored = {
        "txt2img": {"  Keep  ": {"v": 1}, "": {"v": 1}, "Bad": "not an object"},
        "img2img": "not a mapping",
        "extras": {"Nope": {"v": 1}},
    }
    out = gen_presets.user_presets(stored)
    assert out == empty_sets(txt2img={"Keep": {"v": 1}})


def test_defaults_reads_a_name_and_ignores_one_that_is_gone():
    presets = {"txt2img": {"Portrait": {}}, "img2img": {}}
    stored = {"txt2img": "Portrait", "img2img": "Vanished"}
    assert gen_presets.defaults(stored, presets) == no_defaults(txt2img="Portrait")
    # With no preset map to check against, the names are taken as written.
    assert gen_presets.defaults(stored)["img2img"] == "Vanished"
    assert gen_presets.defaults({"txt2img": 7}) == no_defaults()


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------
def test_an_empty_install_lists_nothing(client):
    body = client.get("/api/gen-presets").json()
    assert body["presets"] == empty_sets()
    assert body["defaults"] == no_defaults()


def test_a_preset_is_saved_listed_and_deleted(client):
    saved = client.put("/api/gen-presets/txt2img/Portrait", json={"params": SNAP})
    assert saved.status_code == 200, saved.text
    assert saved.json()["presets"]["txt2img"]["Portrait"] == SNAP

    listed = client.get("/api/gen-presets").json()["presets"]
    assert listed["txt2img"]["Portrait"] == SNAP
    assert listed["img2img"] == {}
    assert client.settings.get("ui.gen_presets")["txt2img"]["Portrait"] == SNAP

    gone = client.delete("/api/gen-presets/txt2img/Portrait")
    assert gone.status_code == 200
    assert gone.json()["presets"]["txt2img"] == {}
    assert client.get("/api/gen-presets").json()["presets"]["txt2img"] == {}


def test_the_two_tabs_keep_separate_sets(client):
    client.put("/api/gen-presets/txt2img/Shared", json={"params": {"v": 1, "a": 1}})
    client.put("/api/gen-presets/img2img/Shared", json={"params": {"v": 1, "a": 2}})
    presets = client.get("/api/gen-presets").json()["presets"]
    assert presets["txt2img"]["Shared"]["a"] == 1
    assert presets["img2img"]["Shared"]["a"] == 2


def test_a_preset_may_be_overwritten(client):
    client.put("/api/gen-presets/txt2img/Portrait", json={"params": {"v": 1, "a": 1}})
    again = client.put(
        "/api/gen-presets/txt2img/Portrait", json={"params": {"v": 1, "a": 2}}
    )
    assert again.status_code == 200
    assert again.json()["presets"]["txt2img"] == {"Portrait": {"v": 1, "a": 2}}


def test_a_dotted_name_survives_the_round_trip(client):
    """A dot in a name must not be read as a branch of the settings tree."""
    saved = client.put("/api/gen-presets/txt2img/v1.5 base", json={"params": SNAP})
    assert saved.status_code == 200, saved.text
    assert client.get("/api/gen-presets").json()["presets"]["txt2img"] == {
        "v1.5 base": SNAP
    }
    assert client.settings.get("ui.gen_presets")["txt2img"]["v1.5 base"] == SNAP


@pytest.mark.parametrize(
    "path, payload",
    [
        ("/api/gen-presets/extras/Nope", {"params": {}}),
        ("/api/gen-presets/txt2img/%20%20", {"params": {}}),
        ("/api/gen-presets/txt2img/" + "x" * 41, {"params": {}}),
        ("/api/gen-presets/txt2img/Nope", {"params": "not an object"}),
    ],
)
def test_a_bad_save_is_refused_with_422(client, path, payload):
    assert client.put(path, json=payload).status_code == 422
    assert client.get("/api/gen-presets").json()["presets"] == empty_sets()


def test_an_oversized_snapshot_is_refused(client):
    huge = {"prompt": "x" * (gen_presets.MAX_SNAPSHOT_BYTES + 1)}
    assert client.put(
        "/api/gen-presets/txt2img/Huge", json={"params": huge}
    ).status_code == 422


def test_the_set_is_capped(client):
    settings = client.settings
    settings.update(
        {
            "ui.gen_presets": {
                "txt2img": {f"p{n}": {"v": 1} for n in range(gen_presets.MAX_PRESETS)},
                "img2img": {},
            }
        }
    )
    assert client.put(
        "/api/gen-presets/txt2img/One more", json={"params": SNAP}
    ).status_code == 422
    # Overwriting one that already exists is still allowed at the cap.
    assert client.put(
        "/api/gen-presets/txt2img/p0", json={"params": SNAP}
    ).status_code == 200
    # ...and the other tab still has all its room.
    assert client.put(
        "/api/gen-presets/img2img/One more", json={"params": SNAP}
    ).status_code == 200


def test_deleting_something_that_is_not_there_is_404(client):
    assert client.delete("/api/gen-presets/txt2img/Ghost").status_code == 404


def test_deleting_from_a_bad_tab_is_422(client):
    assert client.delete("/api/gen-presets/extras/Ghost").status_code == 422


# ---------------------------------------------------------------------------
# the default
# ---------------------------------------------------------------------------
def test_a_default_is_set_and_cleared(client):
    client.put("/api/gen-presets/txt2img/Portrait", json={"params": SNAP})

    setting = client.put("/api/gen-presets/default/txt2img", json={"name": "Portrait"})
    assert setting.status_code == 200, setting.text
    assert setting.json()["defaults"] == no_defaults(txt2img="Portrait")
    assert client.get("/api/gen-presets").json()["defaults"]["txt2img"] == "Portrait"

    cleared = client.put("/api/gen-presets/default/txt2img", json={"name": None})
    assert cleared.status_code == 200
    assert cleared.json()["defaults"]["txt2img"] is None


def test_a_default_that_is_not_a_preset_of_that_tab_is_404(client):
    client.put("/api/gen-presets/img2img/Repaint", json={"params": SNAP})
    assert client.put(
        "/api/gen-presets/default/txt2img", json={"name": "Repaint"}
    ).status_code == 404
    assert client.put(
        "/api/gen-presets/default/img2img", json={"name": "Repaint"}
    ).status_code == 200


def test_a_default_on_a_bad_tab_is_422(client):
    assert client.put(
        "/api/gen-presets/default/extras", json={"name": None}
    ).status_code == 422


def test_deleting_the_default_clears_it(client):
    client.put("/api/gen-presets/txt2img/Portrait", json={"params": SNAP})
    client.put("/api/gen-presets/img2img/Repaint", json={"params": SNAP})
    client.put("/api/gen-presets/default/txt2img", json={"name": "Portrait"})
    client.put("/api/gen-presets/default/img2img", json={"name": "Repaint"})

    body = client.delete("/api/gen-presets/txt2img/Portrait").json()
    assert body["defaults"] == no_defaults(img2img="Repaint")
    assert client.get("/api/gen-presets").json()["defaults"]["txt2img"] is None


def test_a_preset_named_default_does_not_shadow_the_default_route(client):
    """``/gen-presets/default/{tab}`` puts the tab last, so it cannot collide."""
    saved = client.put("/api/gen-presets/txt2img/default", json={"params": SNAP})
    assert saved.status_code == 200, saved.text
    assert client.get("/api/gen-presets").json()["presets"]["txt2img"] == {
        "default": SNAP
    }

    chosen = client.put("/api/gen-presets/default/txt2img", json={"name": "default"})
    assert chosen.status_code == 200, chosen.text
    assert chosen.json()["defaults"]["txt2img"] == "default"
