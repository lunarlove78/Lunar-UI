"""VRAM really leaving the card on a park, a release and a VAE switch.

No GPU and no model files. comfy is stood in for with plain objects, so what
these exercise is the bookkeeping Lunar does around it: which patcher gets
walked to system RAM, how many VAEs a run of jobs builds, and what is left
alone. The one real import is ``torch``, for ``torch.device("cpu")``, which
never touches a driver.
"""

import sys
import types

import pytest

from lunar.core.settings import get_settings
from lunar.engine import models


# ---------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------
class FakeModule:
    """The torch module a ModelPatcher wraps, as far as Lunar touches it."""

    def __init__(self, raises: bool = False):
        self.moved: list[str] = []
        self.device = "cuda:0"
        self.model_loaded_weight_memory = 1234
        self._raises = raises

    def to(self, device):
        if self._raises:
            raise RuntimeError("this module refuses to move")
        self.moved.append(str(device))
        return self


class FakePatcher:
    """A ModelPatcher: it has ``detach``, a ``model`` and a load device."""

    def __init__(self, load_device: str = "cuda:0", dynamic: bool = False,
                 raises: bool = False):
        self.model = FakeModule(raises=raises)
        self.load_device = load_device
        self.detached = 0
        self.unloads: list[tuple] = []
        self._dynamic = dynamic

    def detach(self, unpatch_all=True):
        self.detached += 1
        return self.model

    def is_dynamic(self):
        return self._dynamic

    def partially_unload(self, device_to, memory_to_free=0):
        self.unloads.append((device_to, memory_to_free))
        return memory_to_free


class FakeWrapped:
    """A CLIP or a VAE: it wraps its patcher rather than being one."""

    def __init__(self, patcher: FakePatcher | None = None):
        self.patcher = patcher if patcher is not None else FakePatcher()


class FakeComfy:
    """Every comfy call these tests let through, and a record of them."""

    def __init__(self):
        self.unload_all = 0
        self.empty_cache: list[bool] = []
        self.vaes: list[FakeWrapped] = []
        self.loaded_files: list[str] = []


def checkpoint(**fields) -> models.LoadedCheckpoint:
    """A LoadedCheckpoint with every field a caller did not care about."""
    import pathlib

    base = {
        "name": "test.safetensors",
        "path": pathlib.Path("test.safetensors"),
        "model": None,
        "clip": None,
        "vae": None,
        "arch": models.archs.ArchInfo(
            name="unknown", label="Unknown", prediction="epsilon", ztsnr=False
        ),
    }
    base.update(fields)
    return models.LoadedCheckpoint(**base)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def comfy(monkeypatch):
    """Stand comfy up in ``sys.modules``, and put the real one back after."""
    record = FakeComfy()

    package = types.ModuleType("comfy")
    package.__path__ = []  # so it looks like a package to the import machinery

    mm = types.ModuleType("comfy.model_management")

    def unload_all_models():
        record.unload_all += 1

    def soft_empty_cache(force=False):
        record.empty_cache.append(force)

    mm.unload_all_models = unload_all_models
    mm.soft_empty_cache = soft_empty_cache
    mm.is_device_cpu = lambda device: str(device) == "cpu"

    sd = types.ModuleType("comfy.sd")

    class VAE(FakeWrapped):
        def __init__(self, sd=None):
            super().__init__()
            record.vaes.append(self)

    sd.VAE = VAE

    utils = types.ModuleType("comfy.utils")

    def load_torch_file(path, safe_load=False):
        record.loaded_files.append(str(path))
        return {}

    utils.load_torch_file = load_torch_file

    package.model_management = mm
    package.sd = sd
    package.utils = utils

    for name, module in (
        ("comfy", package),
        ("comfy.model_management", mm),
        ("comfy.sd", sd),
        ("comfy.utils", utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return record


@pytest.fixture
def resident(monkeypatch):
    """Put ``_current`` and ``_parked`` back however a test leaves them."""
    monkeypatch.setattr(models, "_current", None)
    monkeypatch.setattr(models, "_parked", None)
    return models


@pytest.fixture
def vae_dir(tmp_path, monkeypatch):
    """A VAE folder with two files in it, and the setting put back after."""
    settings = get_settings()
    key = models.FOLDER_SETTINGS["vae"][0]
    original = {key: settings.get(key)}
    folder = tmp_path / "vae"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("one.safetensors", "two.safetensors"):
        (folder / name).write_bytes(b"not a real vae")
    settings.update({key: str(folder)}, persist=False)
    try:
        yield folder
    finally:
        settings.update(original, persist=False)


# ---------------------------------------------------------------------------
# park
# ---------------------------------------------------------------------------
def test_park_walks_the_parked_model_to_system_ram(comfy, resident):
    """comfy's own unload leaves --highvram weights on the card, so Lunar
    moves them itself afterwards."""
    import torch

    unet = FakePatcher()
    clip = FakeWrapped()
    loaded = checkpoint(model=unet, clip=clip, base_model=unet, base_clip=clip)

    models.park(loaded)

    assert comfy.unload_all == 1
    assert unet.model.moved == ["cpu"]
    assert clip.patcher.model.moved == ["cpu"]
    # The bookkeeping comfy reads back has to agree with where they now are.
    assert unet.model.device == torch.device("cpu")
    assert unet.model.model_loaded_weight_memory == 0
    # And the collect-and-empty runs after the move, not before it.
    assert comfy.empty_cache == [True]
    assert models.parked() is loaded


def test_park_survives_a_patcher_that_will_not_move(comfy, resident):
    """One stubborn patcher must never be what breaks a model switch."""
    stubborn = FakePatcher(raises=True)
    willing = FakeWrapped()
    loaded = checkpoint(model=stubborn, clip=willing)

    models.park(loaded)

    assert stubborn.model.moved == []
    # The one after it was still tried.
    assert willing.patcher.model.moved == ["cpu"]
    assert comfy.empty_cache == [True]


def test_park_leaves_a_cpu_only_patcher_alone(comfy, resident):
    patcher = FakePatcher(load_device="cpu")
    models.park(checkpoint(model=patcher))
    assert patcher.model.moved == []


def test_park_uses_the_dynamic_patchers_own_unload(comfy, resident):
    """A dynamic patcher's weights live in pinned host buffers; .to() would
    walk straight past that, so its own unload path is used instead."""
    patcher = FakePatcher(dynamic=True)
    models.park(checkpoint(model=patcher))
    assert patcher.model.moved == []
    assert patcher.unloads == [(None, 1e32)]


# ---------------------------------------------------------------------------
# release
# ---------------------------------------------------------------------------
def test_release_detaches_moves_and_then_collects(comfy, resident):
    unet = FakePatcher()
    loaded = checkpoint(model=unet, base_model=unet, vae=FakeWrapped())

    models.release(loaded)

    assert unet.detached == 1
    assert unet.model.moved == ["cpu"]
    assert loaded.model is None and loaded.vae is None
    # Emptied once the last reference was gone, which is the only time it can
    # hand anything back.
    assert comfy.empty_cache == [True]


# ---------------------------------------------------------------------------
# set_vae
# ---------------------------------------------------------------------------
def test_the_same_external_vae_is_built_once(comfy, resident, vae_dir):
    """Every job asks for its VAE; only the first one may read the file."""
    baked = FakeWrapped()
    models._current = checkpoint(vae=baked, baked_vae=baked)

    assert models.set_vae("one.safetensors") == "one.safetensors"
    assert models.set_vae("one.safetensors") == "one.safetensors"
    assert models.set_vae("one.safetensors") == "one.safetensors"

    assert len(comfy.vaes) == 1
    assert len(comfy.loaded_files) == 1
    assert models._current.vae is comfy.vaes[0]


def test_an_edited_vae_file_is_read_again(comfy, resident, vae_dir):
    """The mtime is part of the identity, so replacing the file in place is
    still picked up."""
    baked = FakeWrapped()
    models._current = checkpoint(vae=baked, baked_vae=baked)

    models.set_vae("one.safetensors")
    stored = models._current.vae_mtime
    (vae_dir / "one.safetensors").write_bytes(b"a different vae")
    import os

    os.utime(vae_dir / "one.safetensors", (stored + 10, stored + 10))
    models.set_vae("one.safetensors")

    assert len(comfy.vaes) == 2


def test_changing_vae_drops_the_old_one_and_never_the_baked_one(
    comfy, resident, vae_dir
):
    baked = FakeWrapped()
    models._current = checkpoint(vae=baked, baked_vae=baked)

    models.set_vae("one.safetensors")
    first = comfy.vaes[0]
    models.set_vae("two.safetensors")
    second = comfy.vaes[1]

    assert first is not second
    assert models._current.vae is second
    # The one that was replaced left the card.
    assert first.patcher.model.moved == ["cpu"]
    # The checkpoint's own VAE belongs to the checkpoint and was not touched.
    assert baked.patcher.model.moved == []
    assert baked.patcher.detached == 0


def test_going_back_to_automatic_drops_the_external_vae_only(
    comfy, resident, vae_dir
):
    baked = FakeWrapped()
    models._current = checkpoint(vae=baked, baked_vae=baked)

    models.set_vae("one.safetensors")
    external = comfy.vaes[0]

    assert models.set_vae("Automatic") == "Automatic"
    assert models._current.vae is baked
    assert models._current.vae_path is None
    assert external.patcher.model.moved == ["cpu"]
    assert baked.patcher.model.moved == []


def test_automatic_on_a_split_model_still_refuses(comfy, resident):
    models._current = checkpoint(kind="diffusion_models")
    with pytest.raises(RuntimeError, match="has no VAE of"):
        models.set_vae("Automatic")
