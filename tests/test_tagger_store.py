"""Where a tagger backend is found, and where a download is allowed to land.

No GPU and no network: only the folder arithmetic in :mod:`lunar.tagger.store`
against throwaway directories.
"""

import pytest

from lunar.core.settings import get_settings
from lunar.tagger import store

#: the files REPOS["anime"] insists on
ANIME_FILES = ("model.safetensors", "config.json")


@pytest.fixture
def tagger_dirs(tmp_path):
    """A primary taggers folder and an empty second models tree."""
    settings = get_settings()
    keys = ("paths.taggers", "paths.models_root")
    original = {key: settings.get(key) for key in keys}

    primary = tmp_path / "taggers"
    primary.mkdir()
    second = tmp_path / "second"
    second.mkdir()
    settings.update(
        {"paths.taggers": str(primary), "paths.models_root": str(second)},
        persist=False,
    )
    try:
        yield primary, second
    finally:
        settings.update(original, persist=False)


def fill(folder, names=ANIME_FILES):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"not a real tagger")
    return folder


def test_without_a_models_root_the_primary_folder_is_the_only_one(tmp_path):
    settings = get_settings()
    keys = ("paths.taggers", "paths.models_root")
    original = {key: settings.get(key) for key in keys}
    primary = tmp_path / "taggers"
    settings.update(
        {"paths.taggers": str(primary), "paths.models_root": ""}, persist=False
    )
    try:
        assert store.secondary_root() is None
        assert store.backend_dir("anime") == primary / "anime"
        assert store.is_downloaded("anime") is False
    finally:
        settings.update(original, persist=False)


def test_a_backend_only_in_the_secondary_tree_counts_as_installed(tagger_dirs):
    _primary, second = tagger_dirs
    expected = fill(second / "taggers" / "anime")
    assert store.secondary_root() == second / "taggers"
    assert store.is_downloaded("anime") is True
    assert store.backend_dir("anime") == expected
    assert store.status()["anime"]["downloaded"] is True


def test_a_backend_in_the_primary_folder_still_wins(tagger_dirs):
    primary, second = tagger_dirs
    expected = fill(primary / "anime")
    fill(second / "taggers" / "anime")
    assert store.backend_dir("anime") == expected


def test_a_half_finished_secondary_copy_is_ignored(tagger_dirs):
    primary, second = tagger_dirs
    fill(second / "taggers" / "anime", ("config.json",))
    assert store.is_downloaded("anime") is False
    # so the download target stays in the primary Taggers folder
    assert store.backend_dir("anime") == primary / "anime"


def test_a_missing_secondary_taggers_folder_is_skipped(tagger_dirs):
    primary, _second = tagger_dirs
    assert store.secondary_root() is None
    assert store.backend_dir("furry") == primary / "furry"


def test_an_unknown_backend_is_never_downloaded(tagger_dirs):
    assert store.is_downloaded("nope") is False


# ---------------------------------------------------------------------------
# the two furry checkpoints
# ---------------------------------------------------------------------------
def test_the_furry_repo_is_redrockets_hydra():
    assert store.REPOS["furry"]["repo_id"] == "RedRocket/Hydra"


def test_hydra_35_needs_only_its_own_checkpoint(tagger_dirs):
    primary, _ = tagger_dirs
    fill(primary / "furry" / "models", ("hydra-3.5.safetensors",))
    assert store.is_downloaded("furry", "hydra-3.5.safetensors")
    assert not store.is_downloaded("furry", "jtp-3-hydra.safetensors")
    # without a variant the default JTP-3 files are what counts
    assert not store.is_downloaded("furry")


def test_an_unknown_furry_file_is_judged_by_the_default_lists(tagger_dirs):
    assert store._spec("furry", "mine.safetensors") is store.REPOS["furry"]
    narrowed = store._spec("furry", "hydra-3.5.safetensors")
    assert narrowed["allow_patterns"] == ["models/hydra-3.5.safetensors"]
    assert narrowed["label"].startswith("Hydra 3.5")


def test_status_lists_each_furry_checkpoint(tagger_dirs):
    primary, _ = tagger_dirs
    fill(primary / "furry" / "models", ("hydra-3.5.safetensors",))
    models = store.status()["furry"]["models"]
    assert set(models) == set(store.FURRY_MODELS)
    assert models["hydra-3.5.safetensors"]["downloaded"] is True
    assert models["jtp-3-hydra.safetensors"]["downloaded"] is False
