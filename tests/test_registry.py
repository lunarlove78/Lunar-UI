"""Plugin discovery: a good plugin loads, a broken one is skipped."""

import pytest

from lunar.plugins.registry import Registry


def write_plugin(root, name, body, disabled=False):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "plugin.py").write_text(body, encoding="utf-8")
    if disabled:
        (folder / "DISABLED").write_text("", encoding="utf-8")
    return folder


GOOD = """
def setup(registry):
    @registry.sampler("good_sampler")
    def good_sampler():
        return "ok"

    registry.add("schedulers", "good_schedule", lambda n: [n])
"""

BROKEN_IMPORT = """
raise RuntimeError("exploded at import time")

def setup(registry):
    pass
"""

BROKEN_SETUP = """
def setup(registry):
    registry.sampler("half_registered")(lambda: None)
    raise ValueError("exploded during setup")
"""

NO_SETUP = """
VALUE = 1
"""


def test_good_plugin_registers(tmp_path):
    write_plugin(tmp_path, "good", GOOD)
    reg = Registry()
    infos = reg.discover(tmp_path)

    assert [i.name for i in infos] == ["good"]
    assert infos[0].loaded is True
    assert infos[0].error is None
    assert reg.get("samplers", "good_sampler")() == "ok"
    assert "good_schedule" in reg.names("schedulers")


def test_broken_plugins_are_skipped_not_fatal(tmp_path):
    write_plugin(tmp_path, "good", GOOD)
    write_plugin(tmp_path, "bad_import", BROKEN_IMPORT)
    write_plugin(tmp_path, "bad_setup", BROKEN_SETUP)
    write_plugin(tmp_path, "no_setup", NO_SETUP)

    reg = Registry()
    reg.discover(tmp_path)

    assert reg.plugins["good"].loaded is True
    for name in ("bad_import", "bad_setup", "no_setup"):
        assert reg.plugins[name].loaded is False
        assert reg.plugins[name].error

    # the good plugin still works, and the failure left nothing behind
    assert "good_sampler" in reg.names("samplers")
    assert "half_registered" not in reg.names("samplers")


def test_disabled_and_underscored_folders_are_ignored(tmp_path):
    write_plugin(tmp_path, "off", GOOD, disabled=True)
    write_plugin(tmp_path, "_wip", GOOD)

    reg = Registry()
    assert reg.discover(tmp_path) == []
    assert reg.names("samplers") == []


def test_duplicate_registration_is_rejected_unless_replaced():
    reg = Registry()
    reg.add("samplers", "euler", 1)
    with pytest.raises(ValueError):
        reg.add("samplers", "euler", 2)
    reg.add("samplers", "euler", 2, replace=True)
    assert reg.get("samplers", "euler") == 2


def test_unknown_registry_raises():
    reg = Registry()
    with pytest.raises(KeyError):
        reg.table("nonsense")


def test_shipped_example_plugin_is_disabled():
    from lunar.core import paths

    reg = Registry()
    reg.discover(paths.PLUGINS_DIR)
    assert "example_disabled" not in reg.plugins


def test_shipped_example_plugin_loads_when_enabled(tmp_path):
    import shutil

    from lunar.core import paths

    source = paths.PLUGINS_DIR / "example_disabled"
    target = tmp_path / "example"
    shutil.copytree(source, target)
    (target / "DISABLED").unlink()

    reg = Registry()
    reg.discover(tmp_path)
    assert reg.plugins["example"].loaded is True
    assert "example_linear" in reg.names("schedulers")
    assert "example_panel" in reg.names("ui_panels")
