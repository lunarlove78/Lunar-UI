"""The job-scoped LoRA cache, apply_loras reading from it, and the X/Y/Z job's
cell_positions / preload_note.

No GPU, no torch: the state dicts are fake tensors that count how often a
file is read and where they were moved, comfy is a stub module, and the grids
are captured instead of written.
"""

import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from lunar.engine import lora_cache, models, output
from lunar.engine.prompt import LoraSpec
from lunar.worker import main as worker_main


class FakeTensor:
    def __init__(self, nbytes=1000, device="cpu"):
        self.nbytes = nbytes
        self.device = device

    def numel(self):
        return self.nbytes

    def element_size(self):
        return 1

    def to(self, device):
        return FakeTensor(self.nbytes, device)


@pytest.fixture
def reads(monkeypatch):
    """Replace the disk read; record every path read."""
    seen: list[Path] = []

    def fake_read(path):
        seen.append(Path(path))
        return {"w": FakeTensor(1000)}

    monkeypatch.setattr(lora_cache, "_read", fake_read)
    lora_cache.clear()
    yield seen
    lora_cache.clear()


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"lora")
    return path


# ---------------------------------------------------------------------------
# the cache
# ---------------------------------------------------------------------------
def test_off_reads_from_disk_every_time(reads, tmp_path):
    lora = touch(tmp_path / "a.safetensors")
    lora_cache.state_dict(lora)
    lora_cache.state_dict(lora)
    assert len(reads) == 2


def test_ram_reads_each_file_once(reads, tmp_path):
    a = touch(tmp_path / "a.safetensors")
    b = touch(tmp_path / "b.safetensors")
    note = lora_cache.preload([a, b, a], "ram")
    assert note is None
    assert len(reads) == 2
    for _ in range(3):
        lora_cache.state_dict(a)
        lora_cache.state_dict(b)
    assert len(reads) == 2
    assert lora_cache.state_dict(a)["w"].device == "cpu"


def test_clear_empties_the_cache(reads, tmp_path):
    a = touch(tmp_path / "a.safetensors")
    lora_cache.preload([a], "ram")
    lora_cache.set_overrides({"a": a})
    lora_cache.clear()
    assert lora_cache.cached_count() == 0
    assert lora_cache.override_path("a") is None
    lora_cache.state_dict(a)
    assert len(reads) == 2


def test_a_changed_file_is_read_again(reads, tmp_path):
    a = touch(tmp_path / "a.safetensors")
    lora_cache.preload([a], "ram")
    a.write_bytes(b"a longer lora")
    lora_cache.state_dict(a)
    assert len(reads) == 2


def test_vram_moves_what_fits_and_says_what_did_not(reads, tmp_path, monkeypatch):
    monkeypatch.setattr(lora_cache, "_device", lambda: "cuda:0")
    monkeypatch.setattr(lora_cache, "_vram_budget", lambda reserve=0: 2500)
    files = [touch(tmp_path / f"{name}.safetensors") for name in "abcde"]
    note = lora_cache.preload(files, "vram")
    devices = [lora_cache.state_dict(path)["w"].device for path in files]
    assert devices == ["cuda:0", "cuda:0", "cpu", "cpu", "cpu"]
    assert note == "3 of 5 LoRAs did not fit in VRAM, kept in RAM"
    assert len(reads) == 5


def test_vram_without_a_gpu_keeps_everything_in_ram(reads, tmp_path, monkeypatch):
    monkeypatch.setattr(lora_cache, "_device", lambda: None)
    a = touch(tmp_path / "a.safetensors")
    note = lora_cache.preload([a], "vram")
    assert note == "No GPU: LoRAs kept in RAM"
    assert lora_cache.state_dict(a)["w"].device == "cpu"


def test_vram_reserve_is_passed_to_the_budget(reads, tmp_path, monkeypatch):
    asked: list[int] = []
    monkeypatch.setattr(lora_cache, "_device", lambda: "cuda:0")
    monkeypatch.setattr(
        lora_cache, "_vram_budget", lambda reserve=0: asked.append(reserve) or 10**9
    )
    lora_cache.preload([touch(tmp_path / "a.safetensors")], "vram", reserve=123)
    assert asked == [123]


# ---------------------------------------------------------------------------
# apply_loras
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_comfy(monkeypatch):
    calls: list[tuple] = []

    def load_lora_for_models(model, clip, state_dict, unet, te):
        calls.append((state_dict, unet, te))
        return f"{model}+lora", f"{clip}+lora"

    sd = types.ModuleType("comfy.sd")
    sd.load_lora_for_models = load_lora_for_models
    comfy = types.ModuleType("comfy")
    comfy.sd = sd
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.sd", sd)
    return calls


def loaded_checkpoint():
    return models.LoadedCheckpoint(
        name="base",
        path=Path("base.safetensors"),
        model="model",
        clip="clip",
        vae=None,
        arch=None,
        base_model="model",
        base_clip="clip",
    )


def test_apply_loras_uses_the_override_and_the_cache(reads, fake_comfy, tmp_path):
    a = touch(tmp_path / "a.safetensors")
    b = touch(tmp_path / "b.safetensors")
    lora_cache.set_overrides({"a": a, "b": b})
    lora_cache.preload([a, b], "ram")
    loaded = loaded_checkpoint()

    for _ in range(2):
        models.apply_loras(loaded, [LoraSpec("a", 1.0, 1.0)])
        models.apply_loras(loaded, [LoraSpec("b", 0.5, 0.5)])
    assert len(reads) == 2  # each file read once, at preload
    assert len(fake_comfy) == 4  # but patched every time the set changed
    assert loaded.loras == (("b", 0.5, 0.5),)
    assert loaded.lora_sources == (("b", str(b)),)


def test_the_same_alias_for_another_file_is_patched_again(reads, fake_comfy, tmp_path):
    first = touch(tmp_path / "one" / "a.safetensors")
    second = touch(tmp_path / "two" / "a.safetensors")
    loaded = loaded_checkpoint()
    lora_cache.set_overrides({"a": first})
    models.apply_loras(loaded, [LoraSpec("a", 1.0, 1.0)])
    lora_cache.set_overrides({"a": second})
    models.apply_loras(loaded, [LoraSpec("a", 1.0, 1.0)])
    assert len(fake_comfy) == 2
    assert reads == [first, second]


def test_forget_job_loras_puts_the_model_back(monkeypatch, reads, fake_comfy, tmp_path):
    a = touch(tmp_path / "a.safetensors")
    loaded = loaded_checkpoint()
    lora_cache.set_overrides({"a": a})
    models.apply_loras(loaded, [LoraSpec("a", 1.0, 1.0)])
    monkeypatch.setattr(models, "_current", loaded)
    monkeypatch.setattr(models, "_reclaim_vram", lambda: None)
    assert models.forget_job_loras() is True
    assert loaded.model == "model" and loaded.clip == "clip"
    assert loaded.loras == () and loaded.lora_sources == ()


def test_forget_job_loras_leaves_a_normal_set_alone(monkeypatch):
    loaded = loaded_checkpoint()
    loaded.model = "model+lora"
    loaded.loras = (("x", 1.0, 1.0),)
    monkeypatch.setattr(models, "_current", loaded)
    assert models.forget_job_loras() is False
    assert loaded.model == "model+lora"


# ---------------------------------------------------------------------------
# the job
# ---------------------------------------------------------------------------
@pytest.fixture
def saved(monkeypatch):
    def fake_save(image, infotext, seed, kind="txt2img", jpeg=False):
        return {"path": "grid.jpg", "relative": "grid.jpg", "url": "/grid.jpg", "name": "grid.jpg"}

    monkeypatch.setattr(output, "save_image", fake_save)


def run(x, y=None, options=None, fail_at=None, during=None):
    events: list[dict] = []
    seen: list[dict] = []

    def run_cell(params):
        seen.append(dict(params))
        if during is not None:
            during(params)
        if fail_at is not None and len(seen) == fail_at:
            raise RuntimeError("boom")
        index = len(seen)
        return {
            "status": "completed",
            "images": [{"path": f"c{index}", "relative": "", "url": "", "name": f"c{index}"}],
            "infotexts": [f"Seed: {index}"],
            "seeds": [index],
            "_pil": [Image.new("RGB", (16, 16))],
        }

    result = worker_main.run_xyz(
        events.append,
        None,
        run_cell,
        ctx={},
        job_id="val",
        request={"prompt": "a cat", "seed": 5, "width": 512, "height": 512},
        x=x,
        y=y,
        options=options,
    )
    result["_seen"] = seen
    return result, events


def test_cell_positions_follow_the_cell_images(saved, tmp_path):
    folder = tmp_path / "scan"
    a = touch(folder / "a.safetensors")
    result, events = run(
        {"type": "lora", "values": f'None, "{a}"'},
        {"type": "seed", "values": "1, 2"},
        {"lora_folder": str(folder), "lora_major": True},
    )
    assert result["grid_count"] == 1
    assert result["cell_positions"] == [
        {"x": 0, "y": 0, "z": 0},
        {"x": 0, "y": 1, "z": 0},
        {"x": 1, "y": 0, "z": 0},
        {"x": 1, "y": 1, "z": 0},
    ]
    assert len(result["images"]) == 1 + len(result["cell_positions"])
    assert result["preload_note"] is None
    end = [e for e in events if e["type"] == "job_end"][0]
    assert end["cell_positions"] == result["cell_positions"]
    assert "preload_note" in end
    prompts = [params["prompt"] for params in result["_seen"]]
    assert prompts == ["a cat", "a cat", "a cat <lora:a:1>", "a cat <lora:a:1>"]


def test_the_cache_lives_for_the_job_and_is_cleared_after(saved, reads, tmp_path):
    folder = tmp_path / "scan"
    a = touch(folder / "a.safetensors")
    b = touch(folder / "b.safetensors")
    during: list[tuple] = []

    def look(params):
        during.append((lora_cache.cached_count(), lora_cache.override_path("a")))

    result, _ = run(
        {"type": "lora", "values": f'"{a}", "{b}"'},
        {"type": "seed", "values": "1, 2, 3"},
        {"lora_folder": str(folder), "lora_major": True, "preload": "ram"},
        during=look,
    )
    assert result["status"] == "completed"
    assert sorted(reads) == sorted([a.resolve(), b.resolve()])
    assert all(count == 2 for count, _ in during)
    assert all(path == a.resolve() for _, path in during)
    assert lora_cache.cached_count() == 0
    assert lora_cache.override_path("a") is None


def test_the_cache_is_cleared_when_a_cell_raises(saved, reads, tmp_path):
    folder = tmp_path / "scan"
    a = touch(folder / "a.safetensors")
    with pytest.raises(RuntimeError):
        run(
            {"type": "lora", "values": f'"{a}"'},
            {"type": "seed", "values": "1, 2"},
            {"lora_folder": str(folder), "preload": "ram"},
            fail_at=1,
        )
    assert lora_cache.cached_count() == 0
    assert lora_cache.override_path("a") is None


def test_a_vram_note_reaches_the_result(saved, reads, tmp_path, monkeypatch):
    monkeypatch.setattr(lora_cache, "_device", lambda: "cuda:0")
    monkeypatch.setattr(lora_cache, "_vram_budget", lambda reserve=0: 1500)
    folder = tmp_path / "scan"
    files = [touch(folder / f"{n}.safetensors") for n in "abc"]
    result, events = run(
        {"type": "lora", "values": ", ".join(f'"{f}"' for f in files)},
        options={"lora_folder": str(folder), "preload": "vram"},
    )
    assert result["preload_note"] == "2 of 3 LoRAs did not fit in VRAM, kept in RAM"
    assert [e for e in events if e["type"] == "job_end"][0]["preload_note"] == result["preload_note"]
    assert lora_cache.cached_count() == 0


def test_a_path_outside_the_folder_fails_before_any_cell(saved, tmp_path):
    folder = tmp_path / "scan"
    folder.mkdir()
    evil = touch(tmp_path / "elsewhere" / "evil.safetensors")
    from lunar.engine import xyz

    with pytest.raises(xyz.AxisError):
        run({"type": "lora", "values": f'"{evil}"'}, options={"lora_folder": str(folder)})


def test_a_normal_plot_never_touches_the_cache(saved, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("lora_cache used by a normal plot")

    monkeypatch.setattr(lora_cache, "set_overrides", boom)
    monkeypatch.setattr(lora_cache, "preload", boom)
    monkeypatch.setattr(lora_cache, "clear", boom)
    result, _ = run({"type": "steps", "values": "10, 20"})
    assert result["status"] == "completed"
    assert result["cell_positions"] == [{"x": 0, "y": 0, "z": 0}, {"x": 1, "y": 0, "z": 0}]
    assert result["preload_note"] is None


def test_ram_preload_leaves_files_on_disk_when_ram_is_low(reads, tmp_path, monkeypatch):
    a = touch(tmp_path / "a.safetensors")
    b = touch(tmp_path / "b.safetensors")
    free = iter([lora_cache.RAM_MARGIN + 100, lora_cache.RAM_MARGIN])
    monkeypatch.setattr(lora_cache, "_ram_available", lambda: next(free))
    note = lora_cache.preload([a, b], "ram")
    assert note == "1 of 2 LoRAs not preloaded: low RAM, read from disk"
    assert lora_cache.cached_count() == 1
    assert reads == [a]
