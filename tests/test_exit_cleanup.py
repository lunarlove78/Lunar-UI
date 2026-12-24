"""The pass the launcher makes on the way out.

Every root here is a throwaway ``tmp_path``, and no process is spawned: the
"a restart must not clean" rule is checked against the decision function
rather than against a relaunch.
"""

import pytest

import launch
from lunar.server import clear_cache as cc


class FakeSettings:
    """What :func:`clean_on_exit` asks of the settings, and nothing else."""

    def __init__(self, temp: bool, unsaved: bool) -> None:
        self.flags = {
            "system.clear_temp_on_exit": temp,
            "system.clear_unsaved_on_exit": unsaved,
        }
        self.asked: list[str] = []

    def get_bool(self, key: str, default: bool = False) -> bool:
        self.asked.append(key)
        return self.flags.get(key, default)

    def get_path(self, key: str, default: str = ""):  # pragma: no cover - never hit
        raise AssertionError(f"the roots are named explicitly, not read from {key}")


def write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def roots(tmp_path):
    outputs = tmp_path / "outputs"
    saved = tmp_path / "outputs-saved"
    scratch = tmp_path / "tmp"
    for folder in (outputs, saved, scratch):
        folder.mkdir()
    return outputs, saved, scratch


def run(settings, roots):
    outputs, saved, scratch = roots
    return cc.clean_on_exit(
        settings, outputs_root=outputs, saved_root=saved, tmp_root=scratch
    )


# ---------------------------------------------------------------------------
# the decision
# ---------------------------------------------------------------------------
def test_a_restart_is_not_an_exit():
    assert cc.wanted_on_exit(launch.RESTART_EXIT_CODE, launch.RESTART_EXIT_CODE) is False


@pytest.mark.parametrize("code", [0, 1, 3, 130, -1])
def test_every_other_code_is_an_exit(code):
    assert cc.wanted_on_exit(code, launch.RESTART_EXIT_CODE) is True


def test_the_launcher_asks_the_decision_before_it_cleans(monkeypatch):
    """The restart path must not even reach the settings."""
    calls: list[str] = []
    monkeypatch.setattr(
        cc, "clean_on_exit", lambda settings: calls.append("cleaned")
    )

    launch.clean_on_exit(launch.RESTART_EXIT_CODE)
    assert calls == []

    launch.clean_on_exit(0)
    assert calls == ["cleaned"]


# ---------------------------------------------------------------------------
# what it actually deletes
# ---------------------------------------------------------------------------
def test_the_default_pass_empties_tmp_and_leaves_the_pictures(roots):
    outputs, _saved, scratch = roots
    junk = write(scratch / "work" / "note.bin", "xy")
    picture = write(outputs / "260925" / "t2i-260925-12345.png", "12345")

    report = run(FakeSettings(temp=True, unsaved=False), roots)

    assert report.temp_files == 1 and report.images == 0
    assert not junk.exists()
    assert picture.is_file()


def test_both_switches_off_deletes_nothing(roots):
    outputs, _saved, scratch = roots
    junk = write(scratch / "note.bin")
    picture = write(outputs / "260925" / "keep.png")

    report = run(FakeSettings(temp=False, unsaved=False), roots)

    assert (report.temp_files, report.images) == (0, 0)
    assert junk.is_file() and picture.is_file()


def test_the_second_switch_takes_the_unsaved_pictures_only(roots):
    outputs, saved, scratch = roots
    junk = write(scratch / "note.bin")
    kept = write(outputs / "260925" / "keep.png")
    write(saved / "260925" / "keep.png")
    gone = write(outputs / "260925" / "drop.png")

    report = run(FakeSettings(temp=True, unsaved=True), roots)

    assert report.images == 1 and report.temp_files == 1
    assert not junk.exists() and not gone.exists()
    assert kept.is_file()


def test_the_unsaved_pass_alone_leaves_the_scratch_alone(roots):
    outputs, _saved, scratch = roots
    junk = write(scratch / "note.bin")
    gone = write(outputs / "260925" / "drop.png")

    report = run(FakeSettings(temp=False, unsaved=True), roots)

    assert report.images == 1 and report.temp_files == 0
    assert junk.is_file() and not gone.exists()


def test_a_settings_object_that_throws_does_not_take_the_exit_with_it():
    class Broken:
        def get_bool(self, key, default=False):
            raise RuntimeError("no settings here")

    report = cc.clean_on_exit(Broken())
    assert report.as_dict() == {
        "images": 0,
        "temp_files": 0,
        "bytes": 0,
        "skipped": 0,
    }


# ---------------------------------------------------------------------------
# the temp-only walker
# ---------------------------------------------------------------------------
def test_clear_temp_counts_on_a_dry_run_and_deletes_on_a_real_one(tmp_path):
    scratch = tmp_path / "tmp"
    junk = write(scratch / "deep" / "note.bin", "xyz")

    assert cc.clear_temp(scratch, dry_run=True).temp_files == 1
    assert junk.is_file()

    report = cc.clear_temp(scratch, dry_run=False)
    assert report.temp_files == 1 and report.bytes == 3
    assert not junk.exists()
    # the emptied subfolder goes with it; the root itself stays
    assert not (scratch / "deep").exists() and scratch.is_dir()


def test_clear_temp_given_no_root_does_nothing():
    assert cc.clear_temp(None).as_dict() == {
        "images": 0,
        "temp_files": 0,
        "bytes": 0,
        "skipped": 0,
    }
