"""The Image Browser's metadata reader, one writer per test.

Every image here is 8x8, built in the test, and written under tmp_path. No real
folder is ever read.
"""

import json

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from lunar.browser import metadata

A1111_TEXT = (
    "a moonlit tower, intricate\n"
    "Negative prompt: blurry, watermark\n"
    "Steps: 24, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, "
    "Seed: 12345, Size: 512x768, Model: lunarMix_v3"
)


def png(path, text_chunks=None):
    image = Image.new("RGB", (8, 8), (40, 40, 60))
    info = PngInfo()
    for key, value in (text_chunks or {}).items():
        info.add_text(key, value)
    image.save(path, "PNG", pnginfo=info)
    return path


# ---------------------------------------------------------------------------
# A1111 and friends
# ---------------------------------------------------------------------------
def test_a1111_png_parameters_chunk(tmp_path):
    out = metadata.read(png(tmp_path / "a.png", {"parameters": A1111_TEXT}))

    assert out["source"] == "a1111"
    assert out["prompt"] == "a moonlit tower, intricate"
    assert out["negative"] == "blurry, watermark"
    assert out["steps"] == 24
    assert out["cfg"] == pytest.approx(6.5)
    assert out["seed"] == 12345
    # parse() normalises the display names to Lunar's own sampler ids.
    assert out["sampler"] == "dpmpp_2m"
    assert out["scheduler"] == "karras"
    assert out["model"] == "lunarMix_v3"
    # Size in the infotext wins over the 8x8 container, the way PNG Info reads it.
    assert (out["width"], out["height"]) == (512, 768)
    assert out["format"] == "PNG"
    assert out["infotext"] == A1111_TEXT


def test_params_use_the_infotext_parser_key_names(tmp_path):
    """The UI applies ``params`` directly, so the key shape must not drift."""
    from lunar.engine import infotext

    out = metadata.read(png(tmp_path / "a.png", {"parameters": A1111_TEXT}))
    assert out["params"] == infotext.parse(A1111_TEXT)
    for key in ("prompt", "negative_prompt", "steps", "cfg_scale", "seed", "sampler"):
        assert key in out["params"]


def test_a1111_jpeg_exif_user_comment(tmp_path):
    path = tmp_path / "a.jpg"
    image = Image.new("RGB", (8, 8), (10, 20, 30))
    exif = image.getexif()
    exif.get_ifd(0x8769)[0x9286] = b"UNICODE\x00" + A1111_TEXT.encode("utf-16-be")
    image.save(path, "JPEG", quality=70, exif=exif.tobytes())

    out = metadata.read(path)
    assert out["source"] == "a1111"
    assert out["prompt"] == "a moonlit tower, intricate"
    assert out["seed"] == 12345
    assert out["format"] == "JPEG"


def test_webp_carries_an_infotext_too(tmp_path):
    path = tmp_path / "a.webp"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(path, "WEBP")
    out = metadata.read(path)
    # No metadata was written, so it reads as an ordinary image.
    assert out["source"] == "none"
    assert out["format"] == "WEBP"
    assert (out["width"], out["height"]) == (8, 8)


# ---------------------------------------------------------------------------
# ComfyUI
# ---------------------------------------------------------------------------
COMFY_GRAPH = {
    "4": {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": "sdxl_base.safetensors"},
    },
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red fox in snow"}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "text, logo"}},
    "9": {"class_type": "Reroute", "inputs": {"conditioning": ["6", 0]}},
    "3": {
        "class_type": "KSampler",
        "inputs": {
            "seed": 987654,
            "steps": 30,
            "cfg": 8.0,
            "sampler_name": "euler_ancestral",
            "scheduler": "normal",
            "positive": ["9", 0],
            "negative": ["7", 0],
            "model": ["4", 0],
        },
    },
}


def test_comfyui_prompt_graph(tmp_path):
    out = metadata.read(
        png(tmp_path / "c.png", {"prompt": json.dumps(COMFY_GRAPH)})
    )

    assert out["source"] == "comfyui"
    # The positive link goes through a Reroute, which has to be followed.
    assert out["prompt"] == "a red fox in snow"
    assert out["negative"] == "text, logo"
    assert out["steps"] == 30
    assert out["cfg"] == pytest.approx(8.0)
    assert out["seed"] == 987654
    assert out["sampler"] == "euler_ancestral"
    assert out["scheduler"] == "normal"
    assert out["model"] == "sdxl_base.safetensors"
    assert out["params"]["negative_prompt"] == "text, logo"
    assert out["params"]["cfg_scale"] == pytest.approx(8.0)


def test_comfyui_advanced_sampler_uses_noise_seed(tmp_path):
    graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "hello"}},
        "2": {
            "class_type": "KSamplerAdvanced",
            "inputs": {"noise_seed": 42, "steps": 12, "positive": ["1", 0]},
        },
    }
    out = metadata.read(png(tmp_path / "c.png", {"prompt": json.dumps(graph)}))
    assert out["source"] == "comfyui"
    assert out["seed"] == 42
    assert out["prompt"] == "hello"


def test_a_broken_comfy_graph_does_not_raise(tmp_path):
    out = metadata.read(png(tmp_path / "c.png", {"prompt": "{not json at all"}))
    assert out["source"] == "none"
    assert out["prompt"] is None


# ---------------------------------------------------------------------------
# the other writers
# ---------------------------------------------------------------------------
def test_novelai_comment_blob(tmp_path):
    comment = {
        "prompt": "1girl, starry sky",
        "uc": "lowres, bad anatomy",
        "steps": 28,
        "scale": 11.0,
        "seed": 3141592,
        "sampler": "k_euler_ancestral",
        "noise_schedule": "native",
    }
    out = metadata.read(
        png(
            tmp_path / "n.png",
            {"Software": "NovelAI", "Comment": json.dumps(comment)},
        )
    )
    assert out["source"] == "novelai"
    assert out["prompt"] == "1girl, starry sky"
    assert out["negative"] == "lowres, bad anatomy"
    assert out["steps"] == 28
    assert out["cfg"] == pytest.approx(11.0)
    assert out["seed"] == 3141592
    assert out["sampler"] == "k_euler_ancestral"
    assert out["scheduler"] == "native"


def test_invokeai_metadata(tmp_path):
    data = {
        "positive_prompt": "an oil painting of a harbour",
        "negative_prompt": "sketch",
        "model": {"name": "juggernaut_xl"},
        "seed": 777,
        "steps": 40,
        "cfg_scale": 7.5,
        "scheduler": "dpmpp_2m_k",
        "width": 1024,
        "height": 1024,
    }
    out = metadata.read(
        png(tmp_path / "i.png", {"invokeai_metadata": json.dumps(data)})
    )
    assert out["source"] == "invokeai"
    assert out["prompt"] == "an oil painting of a harbour"
    assert out["negative"] == "sketch"
    assert out["model"] == "juggernaut_xl"
    assert out["seed"] == 777
    assert out["steps"] == 40
    assert out["cfg"] == pytest.approx(7.5)
    assert out["scheduler"] == "dpmpp_2m_k"
    assert (out["width"], out["height"]) == (1024, 1024)


def test_swarmui_sui_image_params(tmp_path):
    data = {
        "sui_image_params": {
            "prompt": "a lighthouse at dusk",
            "negativeprompt": "blur",
            "model": "flux_dev",
            "steps": 20,
            "cfgscale": 3.5,
            "seed": 11,
            "sampler": "euler",
            "scheduler": "simple",
            "width": 1024,
            "height": 768,
        }
    }
    out = metadata.read(png(tmp_path / "s.png", {"parameters": json.dumps(data)}))
    assert out["source"] == "swarmui"
    assert out["prompt"] == "a lighthouse at dusk"
    assert out["negative"] == "blur"
    assert out["model"] == "flux_dev"
    assert out["cfg"] == pytest.approx(3.5)
    assert (out["width"], out["height"]) == (1024, 768)


def test_fooocus_json_parameters(tmp_path):
    data = {
        "prompt": "a brass automaton",
        "negative_prompt": "",
        "base_model": "juggernautXL_v8",
        "steps": 30,
        "guidance_scale": 4.0,
        "seed": "8080",
        "sampler": "dpmpp_2m_sde_gpu",
        "scheduler": "karras",
        "fooocus_scheme": "Fooocus V2",
    }
    out = metadata.read(png(tmp_path / "f.png", {"parameters": json.dumps(data)}))
    assert out["source"] == "fooocus"
    assert out["prompt"] == "a brass automaton"
    assert out["model"] == "juggernautXL_v8"
    assert out["seed"] == 8080
    assert out["cfg"] == pytest.approx(4.0)


def test_no_metadata_at_all(tmp_path):
    out = metadata.read(png(tmp_path / "plain.png"))
    assert out["source"] == "none"
    assert out["params"] is None
    assert out["infotext"] is None
    assert out["prompt"] is None
    assert (out["width"], out["height"]) == (8, 8)


def test_a_file_that_is_not_an_image_is_reported_not_raised(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"this is not a PNG")
    out = metadata.read(path)
    assert out["source"] == "none"
    assert out["width"] is None


# ---------------------------------------------------------------------------
# sidecars and raw values
# ---------------------------------------------------------------------------
def test_sidecar_txt_is_read_as_tags(tmp_path):
    path = png(tmp_path / "t.png", {"parameters": A1111_TEXT})
    path.with_suffix(".txt").write_text("fox, snow, winter\n", encoding="utf-8")
    out = metadata.read(path)
    assert out["tags"] == "fox, snow, winter"


def test_an_oversized_sidecar_is_ignored(tmp_path):
    path = png(tmp_path / "t.png")
    path.with_suffix(".txt").write_text("x" * (metadata.MAX_SIDECAR + 10))
    assert metadata.read(path)["tags"] is None


def test_raw_values_are_truncated_and_boring_keys_dropped(tmp_path):
    huge = json.dumps({"n": "y" * (metadata.MAX_RAW * 2)})
    out = metadata.read(png(tmp_path / "big.png", {"workflow": huge}))
    assert len(out["raw"]["workflow"]) == metadata.MAX_RAW
    assert "icc_profile" not in out["raw"]
