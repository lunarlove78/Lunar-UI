"""Layering, typing, persistence and change listeners."""

import yaml

from lunar.core.settings import Settings, get_settings


def make(tmp_path, defaults: dict, user: dict | None = None) -> Settings:
    defaults_file = tmp_path / "defaults.yaml"
    user_file = tmp_path / "user.yaml"
    defaults_file.write_text(yaml.safe_dump(defaults), encoding="utf-8")
    if user is not None:
        user_file.write_text(yaml.safe_dump(user), encoding="utf-8")
    return Settings(defaults_file=defaults_file, user_file=user_file)


def test_user_overlay_wins_and_defaults_survive(tmp_path):
    s = make(
        tmp_path,
        {"server": {"host": "127.0.0.1", "port": 7860}, "ui": {"theme": "dark"}},
        {"server": {"port": 7861}},
    )
    assert s.get("server.port") == 7861
    assert s.get("server.host") == "127.0.0.1"
    assert s.get("ui.theme") == "dark"


def test_typed_getters(tmp_path):
    s = make(
        tmp_path,
        {"a": {"i": "12", "f": "0.5", "b": "yes", "s": 3}},
    )
    assert s.get_int("a.i") == 12
    assert s.get_float("a.f") == 0.5
    assert s.get_bool("a.b") is True
    assert s.get_str("a.s") == "3"
    assert s.get_int("a.missing", 9) == 9
    assert s.get_bool("a.missing") is False


def test_get_path_resolves_against_root(tmp_path):
    from lunar.core import paths

    s = make(tmp_path, {"paths": {"outputs": "outputs"}})
    assert s.get_path("paths.outputs") == paths.ROOT / "outputs"


def test_set_writes_only_user_yaml(tmp_path):
    s = make(tmp_path, {"server": {"port": 7860, "host": "127.0.0.1"}})
    s.set("server.port", 9000)

    on_disk = yaml.safe_load((tmp_path / "user.yaml").read_text(encoding="utf-8"))
    assert on_disk == {"server": {"port": 9000}}
    # defaults.yaml untouched
    original = yaml.safe_load((tmp_path / "defaults.yaml").read_text(encoding="utf-8"))
    assert original == {"server": {"port": 7860, "host": "127.0.0.1"}}


def test_persistence_survives_reload(tmp_path):
    s = make(tmp_path, {"server": {"port": 7860}})
    s.set("server.port", 9100)
    s.set("new.deep.key", [1, 2, 3])

    again = Settings(
        defaults_file=tmp_path / "defaults.yaml", user_file=tmp_path / "user.yaml"
    )
    assert again.get("server.port") == 9100
    assert again.get("new.deep.key") == [1, 2, 3]


def test_reset_restores_the_default(tmp_path):
    s = make(tmp_path, {"server": {"port": 7860}}, {"server": {"port": 1}})
    assert s.get("server.port") == 1
    s.reset("server.port")
    assert s.get("server.port") == 7860
    assert s.overrides() == {"server": {}}


def test_prune_empty_drops_branches_a_reset_left_behind(tmp_path):
    s = make(
        tmp_path,
        {"a": {"b": 1}, "server": {"port": 7860}},
        {"a": {"b": 2}, "server": {"port": 1}},
    )
    s.reset("a.b", persist=False)
    assert s.overrides() == {"a": {}, "server": {"port": 1}}
    assert s.prune_empty() == 1
    assert s.overrides() == {"server": {"port": 1}}
    # a branch that still holds something is left alone
    assert s.prune_empty() == 0


def test_change_listeners_fire_once_per_real_change(tmp_path):
    s = make(tmp_path, {"a": {"b": 1}})
    seen = []
    s.on_change(lambda key, old, new: seen.append((key, old, new)))

    s.set("a.b", 2)
    s.set("a.b", 2)  # no change, no event
    assert seen == [("a.b", 1, 2)]

    s.update({"a.b": 3, "a.c": "x"})
    assert ("a.b", 2, 3) in seen
    assert ("a.c", None, "x") in seen


def test_a_broken_listener_cannot_break_set(tmp_path):
    s = make(tmp_path, {"a": {"b": 1}})

    def boom(key, old, new):
        raise RuntimeError("nope")

    s.on_change(boom)
    s.set("a.b", 5)
    assert s.get("a.b") == 5


def test_shipped_defaults_are_loadable():
    s = get_settings()
    assert s.get_int("server.port") == 7860
    assert s.get_str("server.host") == "127.0.0.1"
    assert s.get_bool("server.autolaunch_browser") is True
    assert s.get_float("worker.stop_ack_timeout") == 3.0
