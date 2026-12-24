"""The palette: validation, migration, and the four /api/themes routes."""

import pytest
from fastapi.testclient import TestClient

from lunar.core import paths, theme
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


# ---------------------------------------------------------------------------
# the token set
# ---------------------------------------------------------------------------
def test_the_keys_are_listed_once_each():
    assert len(theme.THEME_KEYS) == len(set(theme.THEME_KEYS))


@pytest.mark.parametrize("name", sorted(theme.BUILTINS))
def test_every_builtin_is_complete_and_legal(name):
    colors = theme.BUILTINS[name]
    assert set(colors) == set(theme.THEME_KEYS)
    for key, value in colors.items():
        assert theme.normalise_hex(value) == value, f"{name}.{key}"


def test_the_tints_differ_only_in_their_surfaces():
    tinted = {"ink", "panel", "panel-hi", "panel-lift", "scrim-color"}
    for key in theme.THEME_KEYS:
        if key in tinted:
            continue
        assert theme.BLUE[key] == theme.WARM[key], key
        assert theme.VIOLET[key] == theme.WARM[key], key


def test_lunar_re_tints_the_surfaces_and_lifts_the_text():
    # Lunar is warm's accents on violet-slate surfaces with brighter text; the
    # accents, strokes, buttons and overlays it does not touch are warm's.
    changed = {
        "ink": "#151423",
        "panel": "#2d2945",
        "panel-hi": "#353254",
        "panel-lift": "#473d74",
        "bone": "#e0e0e0",
        "dim": "#d2cec4",
        "quiet": "#aea99d",
        "scrim-color": "#12101d",
    }
    for key in theme.THEME_KEYS:
        expected = changed.get(key, theme.WARM[key])
        assert theme.LUNAR[key] == expected, key


def test_lunar_is_the_default_built_in():
    assert theme.DEFAULT_PRESET == "Lunar"
    assert theme.BUILTINS[theme.DEFAULT_PRESET] is theme.LUNAR
    assert list(theme.BUILTINS) == ["Lunar", "Warm", "Blue", "Violet"]


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "given, expected",
    [
        ("#E9E3D4", "#e9e3d4"),
        ("  #100e0b ", "#100e0b"),
        ("#abc", "#aabbcc"),
        ("#FFF", "#ffffff"),
    ],
)
def test_normalise_hex_accepts_a_colour(given, expected):
    assert theme.normalise_hex(given) == expected


@pytest.mark.parametrize(
    "given",
    ["", "#", "#12", "#1234", "#12345", "#1234567", "red", "rgb(1,2,3)",
     "e9e3d4", "#gggggg", None, 7, {}],
)
def test_normalise_hex_refuses_anything_else(given):
    assert theme.normalise_hex(given) is None


def test_clean_colors_fills_the_holes_from_the_default():
    cleaned = theme.clean_colors({"ink": "#ABC"})
    assert cleaned["ink"] == "#aabbcc"
    assert cleaned["panel"] == theme.LUNAR["panel"]
    assert set(cleaned) == set(theme.THEME_KEYS)


# ---------------------------------------------------------------------------
# the optional overrides
#
# A set that does not name them is complete, which is what keeps every preset
# saved before they existed valid; there is nothing to fill them from, so they
# must never appear in a cleaned set that did not ask for them.
# ---------------------------------------------------------------------------
def test_the_optional_keys_are_not_part_of_the_palette():
    assert not set(theme.OPTIONAL_THEME_KEYS) & set(theme.THEME_KEYS)
    for name, colors in theme.BUILTINS.items():
        for key in theme.OPTIONAL_THEME_KEYS:
            assert key not in colors, f"{name}.{key}"


def test_clean_colors_leaves_an_optional_key_out_when_it_is_not_given():
    cleaned = theme.clean_colors({"ink": "#abcdef"})
    for key in theme.OPTIONAL_THEME_KEYS:
        assert key not in cleaned


def test_clean_colors_keeps_an_optional_key_that_is_given():
    cleaned = theme.clean_colors({"gen-bg": "#ABC", "gen-fg": "#102030"})
    assert cleaned["gen-bg"] == "#aabbcc"
    assert cleaned["gen-fg"] == "#102030"
    assert cleaned["panel"] == theme.LUNAR["panel"]


def test_clean_colors_still_refuses_a_bad_optional_value():
    with pytest.raises(ValueError):
        theme.clean_colors({"gen-bg": "red"})


def test_a_preset_may_carry_an_optional_key_and_may_leave_it_out():
    kept = theme.user_presets(
        {"Loud": {"gen-bg": "#ABCDEF"}, "Plain": {"ink": "#010203"}}
    )
    assert kept["Loud"]["gen-bg"] == "#abcdef"
    assert "gen-bg" not in kept["Plain"]


def test_the_saved_colours_carry_an_optional_key_through():
    read = theme.colors_from_settings({"gen-fg": "#ABCDEF"}, None)
    assert read["gen-fg"] == "#abcdef"
    assert "gen-bg" not in read


@pytest.mark.parametrize(
    "payload",
    [
        {"nonsense": "#000000"},
        {"ink": "red"},
        {"ink": None},
        {"ink": "#12345"},
        [],
        "warm",
    ],
)
def test_clean_colors_refuses_bad_input(payload):
    with pytest.raises(ValueError):
        theme.clean_colors(payload)


@pytest.mark.parametrize(
    "name", ["", "   ", "x" * (theme.MAX_NAME + 1), "Lunar", "Warm", 7, None]
)
def test_clean_name_refuses_a_bad_name(name):
    with pytest.raises(ValueError):
        theme.clean_name(name)


def test_clean_name_trims_and_keeps_a_good_one():
    assert theme.clean_name("  Midnight  ") == "Midnight"
    assert theme.clean_name("x" * theme.MAX_NAME) == "x" * theme.MAX_NAME


def test_user_presets_drops_the_unusable_and_the_builtin():
    kept = theme.user_presets(
        {
            "Lunar": {"ink": "#ffffff"},
            "Warm": {"ink": "#ffffff"},
            "": {"ink": "#ffffff"},
            "Mine": {"ink": "#010203", "nope": "#ffffff", "panel": "not a colour"},
            "Broken": "not a mapping",
        }
    )
    assert sorted(kept) == ["Mine"]
    assert kept["Mine"]["ink"] == "#010203"
    assert kept["Mine"]["panel"] == theme.LUNAR["panel"]
    assert "nope" not in kept["Mine"]


# ---------------------------------------------------------------------------
# migration
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "stored, expected",
    [
        ("lunar", "Lunar"),
        ("warm", "Warm"),
        ("blue", "Blue"),
        ("  VIOLET ", "Violet"),
        ("dark", "Warm"),
        ("dark-ish", "Lunar"),
        ("", "Lunar"),
        (None, "Lunar"),
        (7, "Lunar"),
    ],
)
def test_preset_for_legacy_theme(stored, expected):
    assert theme.preset_for_legacy_theme(stored) == expected


def test_colors_come_from_the_legacy_theme_when_none_are_saved():
    assert theme.colors_from_settings(None, "violet") == theme.VIOLET
    assert theme.colors_from_settings({}, "blue") == theme.BLUE
    assert theme.colors_from_settings(None, "dark") == theme.WARM


def test_a_saved_set_beats_the_legacy_theme():
    assert theme.colors_from_settings({"ink": "#010203"}, "blue")["ink"] == "#010203"


def test_the_route_migrates_an_install_that_only_has_ui_theme(client):
    client.settings.set("ui.theme", "blue")
    body = client.get("/api/themes").json()
    assert body["colors"] == theme.BLUE
    assert body["presets"] == {}
    assert set(body["builtins"]) == {"Lunar", "Warm", "Blue", "Violet"}


def test_the_route_migrates_a_legacy_dark_install(client):
    client.settings.set("ui.theme", "dark")
    assert client.get("/api/themes").json()["colors"] == theme.WARM


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------
def test_colors_round_trip_through_user_yaml(client):
    response = client.put("/api/themes/colors", json={"colors": {"ink": "#010203"}})
    assert response.status_code == 200, response.text
    assert response.json()["colors"]["ink"] == "#010203"
    assert client.settings.get("ui.theme_colors")["ink"] == "#010203"
    assert client.get("/api/themes").json()["colors"]["ink"] == "#010203"


@pytest.mark.parametrize(
    "payload",
    [{"colors": {"nonsense": "#000000"}}, {"colors": {"ink": "red"}}, {"colors": "warm"}],
)
def test_bad_colors_are_refused_with_422(client, payload):
    assert client.put("/api/themes/colors", json=payload).status_code == 422
    assert client.settings.get("ui.theme_colors") == {}


def test_a_preset_is_saved_listed_and_deleted(client):
    saved = client.put("/api/themes/presets/Midnight", json={"colors": {"ink": "#010203"}})
    assert saved.status_code == 200, saved.text
    assert saved.json()["presets"]["Midnight"]["ink"] == "#010203"

    listed = client.get("/api/themes").json()["presets"]
    assert listed["Midnight"]["ink"] == "#010203"
    assert listed["Midnight"]["panel"] == theme.LUNAR["panel"]

    gone = client.delete("/api/themes/presets/Midnight")
    assert gone.status_code == 200
    assert gone.json()["presets"] == {}
    assert client.get("/api/themes").json()["presets"] == {}


def test_a_preset_may_be_overwritten(client):
    client.put("/api/themes/presets/Midnight", json={"colors": {"ink": "#010203"}})
    client.put("/api/themes/presets/Midnight", json={"colors": {"ink": "#040506"}})
    presets = client.get("/api/themes").json()["presets"]
    assert list(presets) == ["Midnight"]
    assert presets["Midnight"]["ink"] == "#040506"


@pytest.mark.parametrize("name", ["Lunar", "Warm", "Blue", "Violet"])
def test_a_builtin_name_cannot_be_taken(client, name):
    response = client.put(f"/api/themes/presets/{name}", json={"colors": {}})
    assert response.status_code == 422
    assert client.get("/api/themes").json()["presets"] == {}


def test_an_over_long_preset_name_is_refused(client):
    long = "x" * (theme.MAX_NAME + 1)
    assert client.put(f"/api/themes/presets/{long}", json={"colors": {}}).status_code == 422


def test_bad_preset_colors_are_refused(client):
    response = client.put("/api/themes/presets/Midnight", json={"colors": {"ink": "red"}})
    assert response.status_code == 422
    assert client.get("/api/themes").json()["presets"] == {}


def test_there_is_a_ceiling_on_how_many_presets_may_be_kept(client):
    full = {f"Preset {index}": dict(theme.WARM) for index in range(theme.MAX_PRESETS)}
    client.settings.set("ui.theme_presets", full)

    refused = client.put("/api/themes/presets/One More", json={"colors": {}})
    assert refused.status_code == 422

    # An existing one may still be overwritten: that does not grow the list.
    assert client.put("/api/themes/presets/Preset 0", json={"colors": {}}).status_code == 200


def test_deleting_a_preset_that_is_not_there_is_a_404(client):
    assert client.delete("/api/themes/presets/Nope").status_code == 404
