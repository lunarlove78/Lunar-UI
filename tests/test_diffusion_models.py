"""Split diffusion models, the Anima arch, and the one parked model.

No GPU and no comfy: every model object here is a stand-in, and the two code
paths that would touch comfy (the actual load, and pushing a parked model out
of VRAM) are either not reached or already tolerate comfy being absent.
"""

from types import SimpleNamespace

import pytest

from lunar.core.settings import get_settings
from lunar.engine import archs, models, pipeline


# ---------------------------------------------------------------------------
# how a model is named
# ---------------------------------------------------------------------------
def test_a_plain_name_is_a_checkpoint():
    assert models.split_model_ref("sdxl/foo.safetensors") == (
        "checkpoints",
        "sdxl/foo.safetensors",
    )
    assert not models.is_diffusion_ref("foo.safetensors")


def test_a_prefixed_name_is_a_diffusion_model():
    assert models.split_model_ref("diffusion_models/anima.safetensors") == (
        "diffusion_models",
        "anima.safetensors",
    )
    assert models.is_diffusion_ref("diffusion_models/anima.safetensors")


def test_backslashes_are_read_the_same_way():
    assert models.split_model_ref("diffusion_models\\anima.safetensors") == (
        "diffusion_models",
        "anima.safetensors",
    )


def test_the_prefix_is_added_once():
    once = models.diffusion_ref("anima.safetensors")
    assert once == "diffusion_models/anima.safetensors"
    assert models.diffusion_ref(once) == once


# ---------------------------------------------------------------------------
# folders and listing
# ---------------------------------------------------------------------------
@pytest.fixture
def model_dirs(tmp_path):
    """Point every model folder at *tmp_path*, and put the caches back after."""
    settings = get_settings()
    keys = [key for key, _ in models.FOLDER_SETTINGS.values()]
    original = {key: settings.get(key) for key in keys}
    original["paths.models_root"] = settings.get("paths.models_root")

    for kind, (key, _) in models.FOLDER_SETTINGS.items():
        folder = tmp_path / kind
        folder.mkdir(parents=True, exist_ok=True)
        settings.update({key: str(folder)}, persist=False)
    settings.update({"paths.models_root": ""}, persist=False)
    models.refresh_all()
    try:
        yield tmp_path
    finally:
        settings.update(original, persist=False)
        models.refresh_all()


def touch(path, name):
    file = path / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"not a real model")
    return file


def test_the_two_new_kinds_have_folders_of_their_own(model_dirs):
    assert models.folder("diffusion_models") == model_dirs / "diffusion_models"
    assert models.folder("text_encoders") == model_dirs / "text_encoders"


def test_a_models_root_also_supplies_comfys_older_names(model_dirs):
    settings = get_settings()
    root = model_dirs / "root"
    (root / "unet").mkdir(parents=True, exist_ok=True)
    (root / "clip").mkdir(parents=True, exist_ok=True)
    settings.update({"paths.models_root": str(root)}, persist=False)
    try:
        assert root / "unet" in models.folders("diffusion_models")
        assert root / "clip" in models.folders("text_encoders")
    finally:
        settings.update({"paths.models_root": ""}, persist=False)


def test_the_listing_carries_both_new_lists(model_dirs, monkeypatch):
    touch(model_dirs / "diffusion_models", "anima.safetensors")
    touch(model_dirs / "text_encoders", "qwen3.safetensors")
    models.refresh_all()
    monkeypatch.setattr(
        "lunar.engine.upscalers.upscaler_list", lambda: [], raising=False
    )

    listing = models.listing()
    assert listing["diffusion_models"] == ["anima.safetensors"]
    assert listing["text_encoders"] == ["qwen3.safetensors"]
    # bare names: the prefix is how the UI and a job refer to one
    assert listing["checkpoints"] == []


# ---------------------------------------------------------------------------
# a diffusion model needs both of its companions
# ---------------------------------------------------------------------------
def test_loading_a_diffusion_model_without_a_text_encoder_says_so(model_dirs):
    touch(model_dirs / "diffusion_models", "anima.safetensors")
    models.refresh_all()
    with pytest.raises(RuntimeError) as caught:
        models.load_checkpoint("diffusion_models/anima.safetensors")
    message = str(caught.value)
    assert "text encoder" in message
    assert "anima.safetensors" in message


class FakeComfySd:
    """Stands in for ``comfy.sd``, recording what the loader asked it for.

    ``baked_clip`` is what a checkpoint's own text encoder comes back as: a
    stand-in normally, ``None`` for the file that has none of its own.
    """

    class CLIPType:
        STABLE_DIFFUSION = "stable_diffusion"

    def __init__(self):
        self.calls = []
        self.baked_clip = True

    def load_checkpoint_guess_config(
        self,
        path,
        output_vae=True,
        output_clip=True,
        output_clipvision=False,
        embedding_directory=None,
    ):
        self.calls.append(("checkpoint", path, output_clip))
        clip = SimpleNamespace(tag="baked") if output_clip and self.baked_clip else None
        return (
            SimpleNamespace(tag="unet"),
            clip,
            SimpleNamespace(tag="vae"),
            None,
        )

    def load_diffusion_model(self, path):
        self.calls.append(("diffusion", path))
        return SimpleNamespace(tag="unet")

    def load_clip(self, paths, embedding_directory=None, clip_type=None):
        self.calls.append(("clip", tuple(paths), clip_type))
        return SimpleNamespace(tag="te")

    def kinds(self):
        return [call[0] for call in self.calls]

    def one(self, kind):
        found = [call for call in self.calls if call[0] == kind]
        assert len(found) == 1, f"expected one {kind} load, got {len(found)}"
        return found[0]


@pytest.fixture
def fake_comfy(monkeypatch):
    """A comfy that loads nothing, and an arch that describes anything."""
    import sys

    fake = FakeComfySd()
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(sd=fake))
    monkeypatch.setitem(sys.modules, "comfy.sd", fake)
    monkeypatch.setattr(archs, "apply_overrides", lambda model, **_kw: model)
    monkeypatch.setattr(
        archs,
        "describe",
        lambda _model: archs.ArchInfo(
            name="sdxl", label="SDXL", prediction="eps", ztsnr=False
        ),
    )
    # Parking touches nothing on the objects above; releasing would.
    monkeypatch.setattr(models, "_can_park", lambda _loaded: True)
    return fake


def test_a_checkpoint_with_no_text_encoder_loads_its_own(
    model_dirs, no_resident, fake_comfy
):
    touch(model_dirs / "checkpoints", "sdxl.safetensors")
    models.refresh_all()

    loaded = models.load_checkpoint("sdxl.safetensors")

    assert loaded.text_encoder_name == ""
    assert loaded.clip.tag == "baked"
    assert fake_comfy.one("checkpoint")[2] is True
    assert "clip" not in fake_comfy.kinds()


def test_the_same_checkpoint_twice_is_loaded_once(model_dirs, no_resident, fake_comfy):
    """The reload bug: an identity built one way must match one built the other."""
    touch(model_dirs / "checkpoints", "sdxl.safetensors")
    models.refresh_all()

    first = models.load_checkpoint("sdxl.safetensors")
    again = models.load_checkpoint("sdxl.safetensors")

    assert again is first
    assert fake_comfy.kinds() == ["checkpoint"]


def test_a_text_encoder_on_a_checkpoint_replaces_its_own(
    model_dirs, no_resident, fake_comfy
):
    touch(model_dirs / "checkpoints", "sdxl.safetensors")
    touch(model_dirs / "text_encoders", "qwen3.safetensors")
    models.refresh_all()

    loaded = models.load_checkpoint("sdxl.safetensors", text_encoder="qwen3.safetensors")

    # the checkpoint's own text encoder was never built
    assert fake_comfy.one("checkpoint")[2] is False
    _, paths, clip_type = fake_comfy.one("clip")
    assert paths[0].endswith("qwen3.safetensors")
    assert clip_type == "stable_diffusion"
    assert loaded.clip.tag == "te"
    assert loaded.text_encoder_name == "qwen3.safetensors"
    # it still has the checkpoint's own VAE, unlike a split model
    assert loaded.vae.tag == "vae"


def test_a_checkpoint_with_a_text_encoder_twice_is_loaded_once(
    model_dirs, no_resident, fake_comfy
):
    touch(model_dirs / "checkpoints", "sdxl.safetensors")
    touch(model_dirs / "text_encoders", "qwen3.safetensors")
    models.refresh_all()

    first = models.load_checkpoint("sdxl.safetensors", text_encoder="qwen3.safetensors")
    again = models.load_checkpoint("sdxl.safetensors", text_encoder="qwen3.safetensors")

    assert again is first
    assert fake_comfy.kinds() == ["checkpoint", "clip"]


def test_changing_the_text_encoder_is_a_different_model(
    model_dirs, no_resident, fake_comfy
):
    touch(model_dirs / "checkpoints", "sdxl.safetensors")
    touch(model_dirs / "text_encoders", "qwen3.safetensors")
    models.refresh_all()

    first = models.load_checkpoint("sdxl.safetensors")
    second = models.load_checkpoint("sdxl.safetensors", text_encoder="qwen3.safetensors")

    assert second is not first
    assert fake_comfy.kinds() == ["checkpoint", "checkpoint", "clip"]


def test_a_checkpoint_with_no_text_encoder_at_all_says_to_pick_one(
    model_dirs, no_resident, fake_comfy
):
    touch(model_dirs / "checkpoints", "unet-only.safetensors")
    models.refresh_all()
    fake_comfy.baked_clip = False

    with pytest.raises(RuntimeError) as caught:
        models.load_checkpoint("unet-only.safetensors")
    assert "Text encoder" in str(caught.value)


def test_a_diffusion_model_loads_its_unet_and_the_named_text_encoder(
    model_dirs, no_resident, fake_comfy
):
    touch(model_dirs / "diffusion_models", "anima.safetensors")
    touch(model_dirs / "text_encoders", "qwen3.safetensors")
    models.refresh_all()

    loaded = models.load_checkpoint(
        "diffusion_models/anima.safetensors", text_encoder="qwen3.safetensors"
    )

    assert fake_comfy.kinds() == ["diffusion", "clip"]
    assert fake_comfy.one("clip")[1][0].endswith("qwen3.safetensors")
    assert loaded.kind == "diffusion_models"
    assert loaded.text_encoder_name == "qwen3.safetensors"
    # a split model has no VAE of its own; set_vae() makes one be picked
    assert loaded.vae is None


def fake_loaded(kind="diffusion_models", name="diffusion_models/anima.safetensors"):
    return models.LoadedCheckpoint(
        name=name,
        path=__import__("pathlib").Path(name),
        model=SimpleNamespace(),
        clip=SimpleNamespace(),
        vae=None,
        arch=archs.ArchInfo(name="anima", label="Anima", prediction="flow", ztsnr=False),
        kind=kind,
        text_encoder_name="qwen3.safetensors" if kind == "diffusion_models" else "",
    )


@pytest.fixture
def no_resident():
    """Leave the module's resident and parked slots as they were found."""
    before = (models._current, models._parked)
    models._current = None
    models._parked = None
    try:
        yield
    finally:
        models._current, models._parked = before


def test_a_diffusion_model_refuses_an_automatic_vae(no_resident):
    models._current = fake_loaded()
    with pytest.raises(RuntimeError) as caught:
        models.set_vae("Automatic")
    assert "VAE" in str(caught.value)


def test_a_diffusion_model_refuses_no_vae_at_all(no_resident):
    models._current = fake_loaded()
    with pytest.raises(RuntimeError):
        models.set_vae("None")


def test_a_plain_checkpoint_still_takes_automatic(no_resident):
    loaded = fake_loaded(kind="checkpoints", name="sdxl.safetensors")
    loaded.baked_vae = "the checkpoint's own"
    models._current = loaded
    assert models.set_vae("Automatic") == "Automatic"
    assert loaded.vae == "the checkpoint's own"


# ---------------------------------------------------------------------------
# the Anima arch
# ---------------------------------------------------------------------------
class FakeSampling:
    """Stands in for a rectified-flow ``model_sampling``."""


def fake_model(config_name="Anima", image_model="anima", sampling=None):
    config = type(config_name, (), {"unet_config": {"image_model": image_model}})()
    return SimpleNamespace(
        model=SimpleNamespace(model_config=config),
        get_model_object=lambda _name: sampling or FakeSampling(),
    )


def test_anima_is_detected_from_the_comfy_config_class():
    assert archs._is_anima(fake_model())


def test_anima_is_detected_from_the_image_model_key():
    assert archs._is_anima(fake_model(config_name="Something", image_model="anima"))


def test_another_family_is_not_anima():
    assert not archs._is_anima(fake_model(config_name="SDXL", image_model="sdxl"))


def test_the_anima_spec_says_what_the_family_is():
    spec = {s.name: s for s in archs.BUILTIN_ARCHS}["anima"]
    assert spec.label == "Anima"
    assert spec.latent_channels == 16
    assert spec.base_size == 1024
    assert spec.chunk_tokens is None
    assert spec.supports_clip_skip is False


def test_a_flow_model_is_not_reported_as_eps(monkeypatch):
    """The old code called every non-v-pred model "eps", Anima included."""
    import sys

    class CONST:
        pass

    class V_PREDICTION:
        pass

    class Flow(CONST):
        pass

    fake = SimpleNamespace(CONST=CONST, V_PREDICTION=V_PREDICTION)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(model_sampling=fake))
    monkeypatch.setitem(sys.modules, "comfy.model_sampling", fake)
    model = SimpleNamespace(get_model_object=lambda _name: Flow())
    assert archs.prediction_type(model) == "flow"


def test_the_arch_dict_reports_whether_clip_skip_applies():
    info = archs.ArchInfo(
        name="anima",
        label="Anima",
        prediction="flow",
        ztsnr=False,
        latent_channels=16,
        chunk_tokens=None,
        supports_clip_skip=False,
    )
    assert info.as_dict()["supports_clip_skip"] is False
    assert info.as_dict()["latent_channels"] == 16


# ---------------------------------------------------------------------------
# the empty latent
# ---------------------------------------------------------------------------
def loaded_with_format(latent_channels, latent_dimensions):
    fmt = SimpleNamespace(
        latent_channels=latent_channels, latent_dimensions=latent_dimensions
    )
    return SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(latent_format=fmt)),
        arch=archs.ArchInfo(
            name="x",
            label="X",
            prediction="flow",
            ztsnr=False,
            latent_channels=latent_channels,
        ),
    )


def test_a_four_channel_model_still_gets_a_bchw_latent():
    loaded = loaded_with_format(4, 2)
    assert pipeline.empty_latent_shape(loaded, 1024, 768, 2) == (2, 4, 96, 128)


def test_a_sixteen_channel_video_shaped_model_gets_one_frame():
    loaded = loaded_with_format(16, 3)
    assert pipeline.empty_latent_shape(loaded, 1024, 1024, 1) == (1, 16, 1, 128, 128)


def test_the_latent_format_wins_over_the_arch_entry():
    """A family with no arch entry of its own still gets its own channels."""
    loaded = loaded_with_format(16, 2)
    loaded.arch = archs.ArchInfo(
        name="unknown", label="Unknown", prediction="flow", ztsnr=False
    )
    assert pipeline.empty_latent_shape(loaded, 512, 512, 1) == (1, 16, 64, 64)


def test_a_five_dimensional_pixel_tensor_becomes_one_image_per_frame():
    torch = pytest.importorskip("torch")
    pixels = torch.zeros((2, 1, 8, 8, 3))
    assert tuple(pipeline._frames_of(pixels).shape) == (2, 8, 8, 3)
    flat = torch.zeros((2, 8, 8, 3))
    assert pipeline._frames_of(flat) is flat


def test_the_starting_noise_matches_a_five_dimensional_latent():
    torch = pytest.importorskip("torch")
    from lunar.engine import noise as noise_module

    latent = torch.zeros((2, 16, 1, 16, 16))
    spec = noise_module.SeedSpec(seed=1234).resolved()
    noise = pipeline._starting_noise(latent, spec, "cpu")
    assert tuple(noise.shape) == (2, 16, 1, 16, 16)
    # image 1 gets seed+1, so the two frames must not be the same noise
    assert not torch.equal(noise[0], noise[1])


# ---------------------------------------------------------------------------
# the one parked model
# ---------------------------------------------------------------------------
class FakePatcher:
    def __init__(self):
        self.detached = False

    def detach(self, unpatch_all=True):
        self.detached = True


def parkable(name="a.safetensors"):
    loaded = fake_loaded(kind="checkpoints", name=name)
    loaded.model = FakePatcher()
    loaded.base_model = loaded.model
    return loaded


@pytest.fixture
def keep_previous(no_resident):
    settings = get_settings()
    before = settings.get("engine.keep_previous_model")
    settings.update({"engine.keep_previous_model": True}, persist=False)
    try:
        yield settings
    finally:
        settings.update({"engine.keep_previous_model": before}, persist=False)


def test_parking_holds_exactly_one_model(keep_previous):
    first = parkable("first.safetensors")
    second = parkable("second.safetensors")

    models.park(first)
    assert models.parked() is first

    models.park(second)
    assert models.parked() is second
    # the one it replaced was released, not left holding RAM
    assert first.model is None


def test_switching_back_restores_the_parked_model_instead_of_reading_disk(
    keep_previous, monkeypatch
):
    parked = parkable("first.safetensors")
    models.park(parked)
    models._current = parkable("second.safetensors")

    def explode(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("resolve() was called: it read from disk")

    monkeypatch.setattr(models, "resolve", explode)
    restored = models.load_checkpoint("first.safetensors")

    assert restored is parked
    assert models.current() is parked
    # the model being left took the slot the restore emptied
    assert models.parked_name() == "second.safetensors"


def test_a_low_ram_machine_releases_instead_of_parking(keep_previous, monkeypatch):
    monkeypatch.setattr(models, "free_ram", lambda: 1024**3)
    assert models._can_park(parkable()) is False


def test_plenty_of_ram_parks(keep_previous, monkeypatch):
    monkeypatch.setattr(models, "free_ram", lambda: 64 * 1024**3)
    monkeypatch.setattr(models, "_park_size", lambda _loaded: 8 * 1024**3)
    assert models._can_park(parkable()) is True


def test_the_setting_turns_parking_off(keep_previous, monkeypatch):
    keep_previous.update({"engine.keep_previous_model": False}, persist=False)
    monkeypatch.setattr(models, "free_ram", lambda: 64 * 1024**3)
    assert models._can_park(parkable()) is False


def test_unload_all_drops_the_parked_model_too(keep_previous):
    parked = parkable("first.safetensors")
    models.park(parked)
    models._current = parkable("second.safetensors")

    result = models.unload_all()

    assert models.parked() is None
    assert models.current() is None
    assert result["unloaded"] == "second.safetensors"
    assert result["unparked"] == "first.safetensors"
    assert parked.model is None


def test_a_split_model_is_parked_as_both_of_its_files(keep_previous, tmp_path):
    unet = touch(tmp_path, "anima.safetensors")
    encoder = touch(tmp_path, "qwen3.safetensors")
    loaded = fake_loaded()
    loaded.path = unet
    loaded.text_encoder_path = encoder
    assert models._park_size(loaded) == unet.stat().st_size + encoder.stat().st_size


def test_a_restore_needs_the_same_text_encoder(keep_previous, monkeypatch):
    """Same UNet, different text encoder, is a different model."""
    parked = fake_loaded()
    parked.model = FakePatcher()
    parked.base_model = parked.model
    models.park(parked)

    calls = []
    monkeypatch.setattr(
        models, "resolve", lambda kind, name: calls.append((kind, name)) or tmp_pathish()
    )

    def tmp_pathish():
        raise RuntimeError("stop here")

    with pytest.raises(RuntimeError):
        models.load_checkpoint(
            "diffusion_models/anima.safetensors", text_encoder="other.safetensors"
        )
    assert calls == [("diffusion_models", "anima.safetensors")]
    assert models.parked() is parked
