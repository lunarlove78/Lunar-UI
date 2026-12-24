"""Finding a model file that appeared after Lunar started.

No GPU: these only exercise the name -> path lookup and its caches, against
throwaway files in a temp directory.
"""

import pytest

from lunar.core.settings import get_settings
from lunar.engine import models, prompt


@pytest.fixture
def model_dirs(tmp_path):
    """Point every model folder at *tmp_path*, and put the caches back after."""
    settings = get_settings()
    keys = [key for key, _ in models.FOLDER_SETTINGS.values()]
    keys.append("paths.models_root")
    original = {key: settings.get(key) for key in keys}

    for kind, (key, _) in models.FOLDER_SETTINGS.items():
        folder = tmp_path / kind
        folder.mkdir(parents=True, exist_ok=True)
        settings.update({key: str(folder)}, persist=False)
    # Cleared so that a models_root in this machine's own config/user.yaml
    # cannot add a second folder to a test that is not asking for one.
    settings.update({"paths.models_root": ""}, persist=False)
    models.refresh_all()
    try:
        yield tmp_path
    finally:
        settings.update(original, persist=False)
        models.refresh_all()


@pytest.fixture
def models_root(tmp_path, model_dirs):
    """A second models tree at ``tmp_path/root``, laid out like ``models/``."""
    settings = get_settings()
    original = {"paths.models_root": settings.get("paths.models_root")}
    root = tmp_path / "root"
    root.mkdir(parents=True, exist_ok=True)
    settings.update({"paths.models_root": str(root)}, persist=False)
    models.refresh_all()
    try:
        yield root
    finally:
        settings.update(original, persist=False)
        models.refresh_all()


def touch(path, name):
    file = path / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"not a real checkpoint")
    return file


# ---------------------------------------------------------------------------
# resolve()
# ---------------------------------------------------------------------------
def test_a_file_present_at_startup_resolves(model_dirs):
    touch(model_dirs / "lora", "style.safetensors")
    models.refresh_all()
    assert models.resolve("lora", "style.safetensors").name == "style.safetensors"


def test_a_file_added_after_the_scan_is_found_without_a_manual_refresh(model_dirs):
    assert models.scan("checkpoints") == []
    touch(model_dirs / "checkpoints", "late.safetensors")

    # The cached listing is stale, and the name is given without its
    # extension -- which is the path that used to fail outright.
    resolved = models.resolve("checkpoints", "late")
    assert resolved.name == "late.safetensors"
    assert "late.safetensors" in models.scan("checkpoints")


def test_a_file_added_in_a_subfolder_is_found_too(model_dirs):
    models.scan("lora")
    touch(model_dirs / "lora" / "anime", "new.safetensors")
    assert models.resolve("lora", "anime/new.safetensors").is_file()


def test_a_name_that_really_is_missing_still_raises(model_dirs):
    with pytest.raises(FileNotFoundError):
        models.resolve("checkpoints", "nope.safetensors")


def test_an_empty_name_raises(model_dirs):
    with pytest.raises(FileNotFoundError):
        models.resolve("lora", "")


def test_a_name_that_escapes_the_folder_is_refused(model_dirs):
    with pytest.raises(ValueError):
        models.resolve("lora", "../checkpoints/x.safetensors")


def test_rescan_invalidates_the_embedding_cache(model_dirs):
    prompt._known_embeddings()  # prime it
    assert prompt._embedding_names is not None
    models.rescan("embeddings")
    assert prompt._embedding_names is None


# ---------------------------------------------------------------------------
# the embedding name cache
# ---------------------------------------------------------------------------
def test_an_embedding_added_after_the_scan_is_recognised(model_dirs):
    assert prompt._is_known_embedding("badhands") is False  # primes and spends
    prompt.invalidate_embedding_cache()

    touch(model_dirs / "embeddings", "badhands.pt")
    assert prompt._is_known_embedding("badhands") is True
    assert prompt._is_known_embedding("badhands.pt") is True


def test_the_miss_rescan_is_spent_at_most_once_per_generation(
    model_dirs, monkeypatch
):
    """A prompt of ordinary words must not walk the folder once per word."""
    prompt.invalidate_embedding_cache()
    reads = []
    real = prompt._read_embedding_names
    monkeypatch.setattr(
        prompt, "_read_embedding_names", lambda: (reads.append(1), real())[1]
    )

    for word in ("a", "photo", "of", "a", "cat"):
        assert prompt._is_known_embedding(word) is False
    # one read to build the cache, one for the single miss-triggered rescan
    assert len(reads) == 2


# ---------------------------------------------------------------------------
# paths.models_root: a second tree searched alongside the per-type folders
# ---------------------------------------------------------------------------
def test_without_a_models_root_only_the_per_type_folder_is_searched(model_dirs):
    assert models.models_root() is None
    assert models.models_root_subfolder("tags") is None
    assert models.folders("lora") == [model_dirs / "lora"]
    assert models.folder("lora") == model_dirs / "lora"


def test_an_existing_models_root_subfolder_is_searched_too(models_root, model_dirs):
    (models_root / "lora").mkdir()
    assert models.folders("lora") == [model_dirs / "lora", models_root / "lora"]
    # the per-type folder stays the primary one
    assert models.folder("lora") == model_dirs / "lora"


def test_a_missing_models_root_subfolder_is_skipped(models_root, model_dirs):
    assert models.folders("checkpoints") == [model_dirs / "checkpoints"]


def test_scan_merges_both_folders(models_root, model_dirs):
    touch(model_dirs / "lora", "here.safetensors")
    touch(models_root / "lora", "there.safetensors")
    assert models.scan("lora", refresh=True) == [
        "here.safetensors",
        "there.safetensors",
    ]


def test_the_per_type_folder_wins_a_duplicate_name(models_root, model_dirs):
    primary = touch(model_dirs / "vae", "dup.safetensors")
    touch(models_root / "vae", "dup.safetensors")
    assert models.scan("vae", refresh=True) == ["dup.safetensors"]
    assert models.resolve("vae", "dup.safetensors") == primary.resolve()
    assert models.resolve("vae", "dup") == primary


def test_a_model_only_in_the_models_root_resolves(models_root, model_dirs):
    expected = touch(models_root / "checkpoints", "extra.safetensors")
    models.refresh_all()
    assert "extra.safetensors" in models.scan("checkpoints")
    assert models.resolve("checkpoints", "extra.safetensors") == expected.resolve()
    # and without its extension, through the listing
    assert models.resolve("checkpoints", "extra") == expected


def test_a_models_root_model_in_a_subfolder_keeps_its_name(models_root, model_dirs):
    touch(models_root / "lora" / "anime", "new.safetensors")
    assert models.scan("lora", refresh=True) == ["anime/new.safetensors"]
    assert models.resolve("lora", "anime/new.safetensors").is_file()


def test_an_escaping_name_is_still_refused_with_a_models_root(models_root, model_dirs):
    (models_root / "lora").mkdir()
    with pytest.raises(ValueError):
        models.resolve("lora", "../checkpoints/x.safetensors")


def test_an_embedding_only_in_the_models_root_is_recognised(models_root, model_dirs):
    touch(models_root / "embeddings", "faraway.pt")
    prompt.invalidate_embedding_cache()
    assert prompt._is_known_embedding("faraway") is True


def test_every_embeddings_folder_is_offered_to_comfy(models_root, model_dirs):
    """What is passed as ``embedding_directory``: both folders, primary first."""
    (models_root / "embeddings").mkdir()
    assert [str(p) for p in models.folders("embeddings")] == [
        str(model_dirs / "embeddings"),
        str(models_root / "embeddings"),
    ]


def fake_comfy_sd(monkeypatch, captured):
    """A stand-in ``comfy.sd`` that records what it was called with.

    Keeps this test torch-free: the real module pulls in the whole engine, and
    all that is being checked is which folders comfy is told to search.
    """
    import sys
    import types

    module = types.ModuleType("comfy.sd")
    module.CLIPType = types.SimpleNamespace(STABLE_DIFFUSION="sd")

    def load_clip(files, **kwargs):
        captured["load_clip"] = kwargs
        return "clip"

    def load_checkpoint_guess_config(file, **kwargs):
        captured["guess_config"] = kwargs
        return ("model", "clip", "vae", None)

    module.load_clip = load_clip
    module.load_checkpoint_guess_config = load_checkpoint_guess_config
    parent = types.ModuleType("comfy")
    parent.sd = module
    monkeypatch.setitem(sys.modules, "comfy", parent)
    monkeypatch.setitem(sys.modules, "comfy.sd", module)
    return module


def test_a_checkpoint_load_is_told_about_every_embeddings_folder(
    models_root, model_dirs, monkeypatch
):
    import types

    (models_root / "embeddings").mkdir()
    touch(model_dirs / "checkpoints", "plain.safetensors")
    models.refresh_all()

    captured = {}
    fake_comfy_sd(monkeypatch, captured)
    # The two calls the loader makes on whatever comfy handed back
    monkeypatch.setattr(models.archs, "apply_overrides", lambda model, **_: model)
    monkeypatch.setattr(
        models.archs,
        "describe",
        lambda _model: types.SimpleNamespace(
            label="fake", prediction="eps", ztsnr=False, as_dict=dict
        ),
    )
    # restored by monkeypatch, so no fake model is left resident
    monkeypatch.setattr(models, "_current", None)
    monkeypatch.setattr(models, "_parked", None)

    models.load_checkpoint("plain.safetensors")
    assert captured["guess_config"]["embedding_directory"] == [
        str(model_dirs / "embeddings"),
        str(models_root / "embeddings"),
    ]


def test_a_text_encoder_load_is_told_about_every_embeddings_folder(
    models_root, model_dirs, monkeypatch
):
    (models_root / "embeddings").mkdir()
    captured = {}
    fake_comfy_sd(monkeypatch, captured)

    models._load_text_encoder(
        model_dirs / "text_encoders" / "te.safetensors",
        [str(p) for p in models.folders("embeddings")],
    )
    # passed straight through as a list, never flattened back into one string
    assert captured["load_clip"]["embedding_directory"] == [
        str(model_dirs / "embeddings"),
        str(models_root / "embeddings"),
    ]


def test_models_root_subfolder_only_answers_for_a_folder_that_exists(models_root):
    assert models.models_root_subfolder("tags") is None
    (models_root / "tags").mkdir()
    assert models.models_root_subfolder("tags") == models_root / "tags"


# ---------------------------------------------------------------------------
# the TAESD decoder lookup
# ---------------------------------------------------------------------------
def test_a_taesd_decoder_only_in_the_models_root_is_found(models_root, model_dirs):
    from lunar.engine import preview

    expected = touch(models_root / "taesd", "taesd_decoder.pth")
    assert preview.taesd_path("taesd_decoder") == expected


def test_the_taesd_decoder_path_stays_in_the_primary_folder(model_dirs):
    from lunar.engine import preview

    # Nothing on disk: the primary folder is where a download would land.
    assert preview.taesd_path("taesd_decoder") == (
        model_dirs / "taesd" / "taesd_decoder.pth"
    )
    expected = touch(model_dirs / "taesd", "taesdxl_decoder.pth")
    assert preview.taesd_path("taesdxl_decoder") == expected


def test_the_primary_taesd_folder_wins_a_duplicate_decoder(models_root, model_dirs):
    from lunar.engine import preview

    expected = touch(model_dirs / "taesd", "taesd_decoder.pth")
    touch(models_root / "taesd", "taesd_decoder.pth")
    assert preview.taesd_path("taesd_decoder") == expected


# ---------------------------------------------------------------------------
# the comfy escape guard only polices Lunar's own internal folders
# ---------------------------------------------------------------------------
def test_a_model_folder_outside_the_root_is_not_an_escape(tmp_path):
    from lunar.engine import comfy_boot

    table = {
        "checkpoints": ([str(tmp_path / "checkpoints")], set()),
        "clip": ([str(tmp_path / "clip")], set()),
    }
    assert comfy_boot._escaping_folders(table, {"clip"}) == [
        ("clip", str(tmp_path / "clip"))
    ]
