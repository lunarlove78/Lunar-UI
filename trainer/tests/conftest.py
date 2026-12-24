from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SD_SCRIPTS = ROOT / "sd-scripts"
VENV_PYTHON = ROOT / "venv" / "Scripts" / "python.exe"

SCRIPTS = (
    "sdxl_train_network.py",
    "sdxl_train.py",
    "anima_train_network.py",
    "anima_train.py",
)

needs_sd_scripts = pytest.mark.skipif(
    not all((SD_SCRIPTS / s).is_file() for s in SCRIPTS),
    reason="sd-scripts is not installed (run install.bat)",
)


def _png(path, w: int, h: int) -> None:
    from PIL import Image

    Image.new("RGB", (w, h), (90, 70, 60)).save(path)


@pytest.fixture
def fake_model_paths(tmp_path):
    """Dummy-but-existing files/folders so path validation passes."""
    images = tmp_path / "1_images"
    images.mkdir()
    _png(images / "a.png", 64, 64)
    (images / "a.txt").write_text("a photo", encoding="utf-8")

    def _f(name: str) -> str:
        p = tmp_path / name
        p.write_bytes(b"\x00")
        return str(p)

    return {
        "images": str(images),
        "model": _f("model.safetensors"),
        "vae": _f("vae.safetensors"),
        "qwen3": _f("qwen3.safetensors"),
        "llm_adapter": _f("llm_adapter.safetensors"),
    }


def values_for(mode: str, base_values: dict, paths: dict) -> dict:
    """Fill a base preset's blank model/dataset paths with the dummy ones."""
    v = dict(base_values)
    v.pop("subsets", None)
    v["pretrained_model_name_or_path"] = paths["model"]
    v["vae"] = paths["vae"]
    if mode.startswith("anima"):
        v["qwen3"] = paths["qwen3"]
        v["llm_adapter_path"] = paths["llm_adapter"]
    v["train_dir"] = str(Path(paths["images"]).parent)
    return v
