"""Tools: command building, the dataset check and the LoRA metadata reader."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from app import tools
from tests.conftest import needs_sd_scripts

PNG_EXT = ".png"


# ---------------------------------------------------------------- fixtures


def _png(path: Path, w: int, h: int) -> None:
    from PIL import Image

    Image.new("RGB", (w, h), (90, 70, 60)).save(path)


@pytest.fixture
def dataset(tmp_path):
    """Twelve small PNGs; ten of them have a caption."""
    d = tmp_path / "set"
    d.mkdir()
    sizes = [(512, 512), (768, 512), (512, 768), (1024, 1024)]
    for i in range(12):
        w, h = sizes[i % len(sizes)]
        _png(d / f"img{i:02d}{PNG_EXT}", w, h)
        if i < 10:
            (d / f"img{i:02d}.txt").write_text("1girl, solo, smile", encoding="utf-8")
    (d / "notes.md").write_text("not an image", encoding="utf-8")
    return d


@pytest.fixture
def fake_lora(tmp_path):
    """A tiny but real safetensors file with LoRA-shaped keys and metadata."""
    tensors = {
        "lora_unet_block0.lora_down.weight": {
            "dtype": "F16", "shape": [8, 320], "data_offsets": [0, 0]},
        "lora_unet_block0.lora_up.weight": {
            "dtype": "F16", "shape": [320, 8], "data_offsets": [0, 0]},
        "lora_unet_block0.alpha": {
            "dtype": "F16", "shape": [], "data_offsets": [0, 0]},
        "lora_unet_block1.lora_down.weight": {
            "dtype": "F16", "shape": [8, 640], "data_offsets": [0, 0]},
        "lora_unet_block1.lora_up.weight": {
            "dtype": "F16", "shape": [640, 8], "data_offsets": [0, 0]},
    }
    header = dict(tensors)
    header["__metadata__"] = {
        "ss_network_dim": "8",
        "ss_network_alpha": "4",
        "ss_network_module": "networks.lora",
        "ss_sd_model_name": "sdxl_base_1.0.safetensors",
        "modelspec.architecture": "stable-diffusion-xl-v1-base/lora",
    }
    blob = json.dumps(header).encode("utf-8")
    path = tmp_path / "tiny.safetensors"
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
    return path


# ---------------------------------------------------------------- spec


def test_every_tool_is_summarised():
    ids = {t["id"] for t in tools.tools_summary()}
    assert ids == {
        "dataset_check", "lora_extract", "lora_merge",
        "lora_resize", "lora_inspect", "anima_comfy", "tensorboard",
    }
    assert len(ids) == 7
    for t in tools.tools_summary():
        assert t["kind"] in ("job", "panel")
        assert t["title"] and t["blurb"]


def test_panel_tools_do_not_build_a_command():
    for tool_id in ("dataset_check", "lora_inspect", "tensorboard"):
        res = tools.build_command(tool_id, {})
        assert res["command"] == []
        assert res["errors"]


def test_unknown_tool():
    res = tools.build_command("nope", {})
    assert res["errors"] == ["Unknown tool: nope"]


# ---------------------------------------------------------------- commands


@needs_sd_scripts
def test_lora_extract_command(fake_lora, tmp_path):
    res = tools.build_command("lora_extract", {
        "model_org": str(fake_lora),
        "model_tuned": str(fake_lora),
        "save_to": str(tmp_path / "out.safetensors"),
        "dim": 32,
        "conv_dim": "",
        "device": "cuda",
        "save_precision": "fp16",
        "clamp_quantile": 0.99,
        "min_diff": 0.01,
        "load_original_model_to": "cpu",
        "load_tuned_model_to": "cpu",
    })
    assert res["errors"] == []
    cmd = res["command"]
    assert cmd[1].endswith("extract_lora_from_models.py")
    assert "--sdxl" in cmd
    assert cmd[cmd.index("--dim") + 1] == "32"
    assert "--conv_dim" not in cmd  # empty field is not emitted
    assert cmd[cmd.index("--save_precision") + 1] == "fp16"
    assert "--no_metadata" not in cmd


@needs_sd_scripts
def test_lora_merge_command(fake_lora, tmp_path):
    second = tmp_path / "two.safetensors"
    second.write_bytes(fake_lora.read_bytes())
    res = tools.build_command("lora_merge", {
        "save_to": str(tmp_path / "merged.safetensors"),
        "loras": [
            {"path": str(fake_lora), "strength": 0.7},
            {"path": "", "strength": 1},  # blank row is ignored
            {"path": f'"{second}"', "strength": "0.3"},  # pasted with quotes
        ],
        "precision": "float",
        "concat": True,
    })
    assert res["errors"] == []
    assert res["warnings"] == []
    cmd = res["command"]
    assert cmd[1].endswith("sdxl_merge_lora.py")
    mi = cmd.index("--models")
    ri = cmd.index("--ratios")
    assert cmd[mi + 1:ri] == [str(fake_lora), str(second)]
    assert cmd[ri + 1:ri + 3] == ["0.7", "0.3"]
    assert "--concat" in cmd
    assert "--sd_model" not in cmd


@needs_sd_scripts
def test_lora_merge_blank_strength_is_one(fake_lora, tmp_path):
    res = tools.build_command("lora_merge", {
        "save_to": str(tmp_path / "m.safetensors"),
        "loras": [{"path": str(fake_lora), "strength": None}],
    })
    assert res["errors"] == []
    ri = res["command"].index("--ratios")
    assert res["command"][ri + 1] == "1"


def _checkpoint(path: Path, keys: list[str]) -> Path:
    header = {k: {"dtype": "F16", "shape": [0], "data_offsets": [0, 0]} for k in keys}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return path


@needs_sd_scripts
def test_lora_merge_vpred_checkpoint(fake_lora, tmp_path):
    base = _checkpoint(tmp_path / "noob.safetensors",
                       ["model.diffusion_model.x", "v_pred", "ztsnr"])
    second = tmp_path / "two.safetensors"
    second.write_bytes(fake_lora.read_bytes())
    res = tools.build_command("lora_merge", {
        "sd_model": f'  "{base}" ',
        "vpred": True,
        "loras": [
            {"path": str(fake_lora), "strength": 0.8},
            {"path": str(second), "strength": "1.25"},
        ],
        "save_to": str(tmp_path / "out.safetensors"),
        "precision": "float",
        "save_precision": "bf16",
    })
    assert res["errors"] == []
    assert res["warnings"] == []
    cmd = res["command"]
    assert cmd[1].endswith("vpred_merge.py")
    assert cmd[cmd.index("--sd_model") + 1] == str(base)
    m = cmd.index("--models")
    r = cmd.index("--ratios")
    assert cmd[m + 1:r] == [str(fake_lora), str(second)]
    assert cmd[r + 1:r + 3] == ["0.8", "1.25"]
    assert cmd[cmd.index("--save_precision") + 1] == "bf16"
    assert "--concat" not in cmd


@needs_sd_scripts
def test_lora_merge_warns_when_vpred_marker_would_be_lost(fake_lora, tmp_path):
    base = _checkpoint(tmp_path / "noob.safetensors", ["x", "v_pred", "ztsnr"])
    res = tools.build_command("lora_merge", {
        "sd_model": str(base),
        "loras": [{"path": str(fake_lora), "strength": 1}],
        "save_to": str(tmp_path / "out.safetensors"),
    })
    assert res["command"][1].endswith("sdxl_merge_lora.py")
    assert any("loses the marker" in w for w in res["warnings"])


@needs_sd_scripts
def test_lora_merge_checks(fake_lora, tmp_path):
    base = _checkpoint(tmp_path / "eps.safetensors", ["model.diffusion_model.x"])
    res = tools.build_command("lora_merge", {
        "sd_model": str(base),
        "vpred": True,
        "loras": [{"path": str(fake_lora), "strength": "x"},
                  {"path": str(tmp_path / "gone.safetensors"), "strength": 1}],
        "save_to": str(tmp_path / "out.ckpt"),
    })
    assert res["command"] == []
    joined = " ".join(res["errors"])
    assert "strength must be a number" in joined
    assert "does not exist" in joined
    assert ".safetensors" in joined
    assert any("no v_pred marker" in w for w in res["warnings"])

    res = tools.build_command("lora_merge", {
        "sd_model": str(base), "loras": [], "save_to": str(base),
    })
    assert "LoRAs is required." in res["errors"]
    assert any("different file" in e for e in res["errors"])


def test_vpred_merge_script_args():
    from app import vpred_merge
    a = vpred_merge.parse_args([
        "--sd_model", "b.safetensors", "--save_to", "o.safetensors",
        "--models", "a.safetensors", "c.safetensors", "--ratios", "0.5", "1",
    ])
    assert a.ratios == [0.5, 1.0] and a.save_precision == "fp16"
    with pytest.raises(SystemExit):
        vpred_merge.parse_args([
            "--sd_model", "b", "--save_to", "o.safetensors",
            "--models", "a", "--ratios", "0.5", "1",
        ])


@needs_sd_scripts
def test_lora_resize_command(fake_lora, tmp_path):
    res = tools.build_command("lora_resize", {
        "model": str(fake_lora),
        "save_to": str(tmp_path / "small.safetensors"),
        "new_rank": 4,
        "device": "cuda",
        "verbose": True,
    })
    assert res["errors"] == []
    cmd = res["command"]
    assert cmd[1].endswith("resize_lora.py")
    assert cmd[cmd.index("--new_rank") + 1] == "4"
    assert "--verbose" in cmd
    assert "--dynamic_method" not in cmd


def test_lora_resize_dynamic_needs_a_parameter(fake_lora, tmp_path):
    res = tools.build_command("lora_resize", {
        "model": str(fake_lora),
        "save_to": str(tmp_path / "s.safetensors"),
        "dynamic_method": "sv_ratio",
    })
    assert any("dynamic parameter" in e for e in res["errors"])


@needs_sd_scripts
def test_anima_comfy_command(fake_lora, tmp_path):
    out = tmp_path / "comfy.safetensors"
    res = tools.build_command("anima_comfy", {
        "src_path": str(fake_lora), "dst_path": str(out), "reverse": True,
    })
    assert res["errors"] == []
    cmd = res["command"]
    assert cmd[1].endswith("convert_anima_lora_to_comfy.py")
    assert "--reverse" in cmd
    # The two positionals come last and in order.
    assert cmd[-2:] == [str(fake_lora), str(out)]


# ---------------------------------------------------------------- dataset check


def test_dataset_check_counts(dataset):
    res = tools.dataset_check({
        "dataset_dir": str(dataset), "num_repeats": 3,
        "batch_size": 4, "resolution": "1024,1024",
    })
    t = res["total"]
    assert t["images"] == 12          # notes.md is not counted
    assert t["captions"] == 10
    assert t["missing_captions"] == 2
    assert t["effective"] == 36
    assert res["steps_per_epoch"] == 9
    assert len(res["rows"]) == 1
    assert res["rows"][0]["images"] == 12
    assert res["rows"][0]["effective"] == 36
    assert len(res["rows"][0]["missing_examples"]) == 2
    assert res["buckets"]
    assert sum(b["count"] for b in res["buckets"]) == 36


def test_dataset_check_buckets_are_square_for_square_images(tmp_path):
    d = tmp_path / "sq"
    d.mkdir()
    _png(d / "a.png", 1024, 1024)
    res = tools.dataset_check({"dataset_dir": str(d), "resolution": "1024"})
    assert res["buckets"] == [{"w": 1024, "h": 1024, "count": 1}]


def test_dataset_check_reports_a_bad_folder():
    res = tools.dataset_check({"dataset_dir": "Z:/not/here"})
    assert res["errors"]
    assert res["total"]["images"] == 0
    assert res["rows"] == []


def test_dataset_check_rounds_steps_up(dataset):
    res = tools.dataset_check({
        "dataset_dir": str(dataset), "num_repeats": 1, "batch_size": 5,
    })
    assert res["total"]["effective"] == 12
    assert res["steps_per_epoch"] == 3


def test_dataset_check_returns_numbers_only(dataset):
    """No caption text, no tags, no thumbnails: the panel is text only."""
    res = tools.dataset_check({"dataset_dir": str(dataset)})
    blob = json.dumps(res).lower()
    for word in ("1girl", "solo", "smile", "thumb", "base64", "data:image"):
        assert word not in blob
    for row in res["rows"]:
        assert set(row) >= {
            "name", "num_repeats", "images", "captions", "missing_captions",
            "max", "min", "avg", "effective",
        }
        assert row["max"] and row["min"] and row["avg"]


# ---------------------------------------------------------------- LoRA inspect


def test_inspect_lora(fake_lora):
    res = tools.inspect_lora(str(fake_lora))
    assert res["modules"] == 2
    assert res["tensors"] == 5
    assert res["alpha"] == "4"
    assert res["dim"] == "8"
    assert res["network_module"] == "networks.lora"
    assert res["base_model"] == "sdxl_base_1.0.safetensors"
    assert res["ranks"] == [{"rank": 8, "tensors": 4}]
    assert res["dtypes"] == [{"dtype": "F16", "tensors": 5}]
    assert res["training"]["ss_network_dim"] == "8"
    assert "modelspec.architecture" in res["modelspec"]


def test_inspect_rejects_a_non_safetensors(tmp_path):
    p = tmp_path / "thing.ckpt"
    p.write_bytes(b"\x00" * 32)
    with pytest.raises(tools.ToolError):
        tools.inspect_lora(str(p))


def test_inspect_rejects_rubbish(tmp_path):
    p = tmp_path / "junk.safetensors"
    p.write_bytes(b"\x00" * 4)
    with pytest.raises(tools.ToolError):
        tools.inspect_lora(str(p))


def test_inspect_missing_file(tmp_path):
    with pytest.raises(tools.ToolError):
        tools.inspect_lora(str(tmp_path / "gone.safetensors"))
