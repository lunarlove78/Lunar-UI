"""Infotext: what we write, and what other WebUIs write back at us."""

import pytest

from lunar.engine import infotext

# A real A1111 1.9 infotext: pre-1.7 sampler naming, quoted Lora hashes.
A1111_SAMPLE = """masterpiece, 1girl, (blue eyes:1.2)
Negative prompt: worst quality, bad hands
Steps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 2118558483, \
Size: 832x1216, Model hash: 821628644e, Model: ponyDiffusionV6XL, \
Denoising strength: 0.45, Clip skip: 2, Hires upscale: 1.5, Hires steps: 14, \
Hires upscaler: 4x-UltraSharp, \
Lora hashes: "detail_slider: 1a2b3c4d5e6f, style_x: 0f9e8d7c6b5a", \
Version: v1.9.4"""

# A Forge Classic infotext: separate Schedule type, variation seed, RNG.
FORGE_SAMPLE = """a cat sitting on a fence
Negative prompt: dog, blurry
Steps: 20, Sampler: Euler a, Schedule type: SGM Uniform, CFG scale: 5, \
Seed: 1, Size: 1024x1024, Model hash: aabbccddee, Model: noobaiXL, \
VAE: sdxl_vae.safetensors, Variation seed: 77, Variation seed strength: 0.3, \
Seed resize from: 512x512, RNG: CPU, \
Version: f2.0.1v1.10.1-previous-669-g5eb9d3c4"""


# ---------------------------------------------------------------------------
# parsing A1111
# ---------------------------------------------------------------------------
def test_a1111_prompt_and_negative():
    parsed = infotext.parse(A1111_SAMPLE)
    assert parsed["prompt"] == "masterpiece, 1girl, (blue eyes:1.2)"
    assert parsed["negative_prompt"] == "worst quality, bad hands"


def test_a1111_numbers_are_typed():
    parsed = infotext.parse(A1111_SAMPLE)
    assert parsed["steps"] == 28
    assert parsed["cfg_scale"] == 7.0
    assert parsed["seed"] == 2118558483
    assert (parsed["width"], parsed["height"]) == (832, 1216)


def test_a1111_embedded_schedule_is_extracted():
    parsed = infotext.parse(A1111_SAMPLE)
    assert parsed["sampler"] == "dpmpp_2m"
    assert parsed["scheduler"] == "karras"


def test_a1111_quoted_lora_hashes_survive_the_comma_split():
    parsed = infotext.parse(A1111_SAMPLE)
    assert parsed["lora_hashes"] == [
        ("detail_slider", "1a2b3c4d5e6f"),
        ("style_x", "0f9e8d7c6b5a"),
    ]


def test_hires_fields_imply_hires_was_on():
    parsed = infotext.parse(A1111_SAMPLE)
    assert parsed["enable_hr"] is True
    assert parsed["hires_upscale"] == 1.5
    assert parsed["hires_steps"] == 14
    assert parsed["hires_upscaler"] == "4x-UltraSharp"


# ---------------------------------------------------------------------------
# parsing Forge
# ---------------------------------------------------------------------------
def test_forge_separate_schedule_type():
    parsed = infotext.parse(FORGE_SAMPLE)
    assert parsed["sampler"] == "euler_ancestral"
    assert parsed["scheduler"] == "sgm_uniform"


def test_forge_variation_seed():
    parsed = infotext.parse(FORGE_SAMPLE)
    assert parsed["subseed"] == 77
    assert parsed["subseed_strength"] == 0.3


def test_forge_seed_resize_and_rng():
    parsed = infotext.parse(FORGE_SAMPLE)
    assert parsed["seed_resize_from_w"] == 512
    assert parsed["seed_resize_from_h"] == 512
    assert parsed["rng"] == "cpu"


def test_forge_vae_name():
    assert infotext.parse(FORGE_SAMPLE)["vae"] == "sdxl_vae.safetensors"


# ---------------------------------------------------------------------------
# round trip
# ---------------------------------------------------------------------------
FULL = {
    "prompt": "a photo of a cat",
    "negative_prompt": "blurry, jpeg artifacts",
    "steps": 24,
    "sampler": "dpmpp_2m_sde",
    "scheduler": "karras",
    "cfg_scale": 6.5,
    "rescale_cfg": 0.7,
    "seed": 987654321,
    "width": 1024,
    "height": 1536,
    "model_hash": "0123456789",
    "model": "myModel",
    "vae": "sdxl_vae.safetensors",
    "clip_skip": 2,
    "denoising_strength": 0.45,
    "hires_upscale": 1.5,
    "hires_steps": 12,
    "hires_upscaler": "Latent (bicubic)",
    "subseed": 42,
    "subseed_strength": 0.15,
    "seed_resize_from_w": 832,
    "seed_resize_from_h": 1216,
    "rng": "cpu",
    "ensd": 31337,
    "lora_hashes": [("styleA", "aabbccddeeff"), ("styleB", "112233445566")],
}


def test_round_trip_preserves_every_field():
    parsed = infotext.parse(infotext.build(FULL))
    for key, value in FULL.items():
        if key == "sampler":
            assert parsed[key] == value
        elif isinstance(value, float):
            assert parsed[key] == pytest.approx(value)
        else:
            assert parsed[key] == value, key


# ---------------------------------------------------------------------------
# img2img / inpainting fields
# ---------------------------------------------------------------------------
IMG2IMG = {
    "prompt": "a photo of a cat",
    "steps": 20,
    "sampler": "euler",
    "cfg_scale": 7.0,
    "seed": 1,
    "width": 1024,
    "height": 1024,
    "denoising_strength": 0.62,
    "mask_blur": 6,
    "masked_content": "latent noise",
    "inpaint_area": "Only masked",
    "masked_area_padding": 48,
}


def test_denoising_strength_round_trips():
    parsed = infotext.parse(infotext.build({**IMG2IMG, "denoising_strength": 0.35}))
    assert parsed["denoising_strength"] == pytest.approx(0.35)


def test_inpainting_fields_are_written_the_a1111_way():
    text = infotext.build(IMG2IMG)
    assert "Denoising strength: 0.62" in text
    assert "Mask blur: 6" in text
    assert "Masked content: latent noise" in text
    assert "Inpaint area: Only masked" in text
    assert "Masked area padding: 48" in text


def test_inpainting_fields_round_trip():
    parsed = infotext.parse(infotext.build(IMG2IMG))
    assert parsed["mask_blur"] == 6
    assert parsed["masked_content"] == "latent noise"
    assert parsed["inpaint_area"] == "Only masked"
    assert parsed["masked_area_padding"] == 48


def test_a_txt2img_infotext_carries_no_inpainting_keys():
    text = infotext.build({"prompt": "x", "steps": 20, "seed": 1, "cfg_scale": 7.0})
    assert "Mask blur" not in text
    assert "Inpaint area" not in text


def test_written_names_are_the_a1111_ones():
    text = infotext.build(FULL)
    assert "Sampler: DPM++ 2M SDE" in text
    assert "Schedule type: Karras" in text
    assert "Size: 1024x1536" in text
    assert "RNG: CPU" in text


def test_version_line_identifies_lunar():
    assert "Version: Lunar-webui" in infotext.build(FULL)


def test_integers_are_not_written_with_a_decimal_point():
    text = infotext.build({"prompt": "x", "steps": 20, "cfg_scale": 7.0, "seed": 1})
    assert "CFG scale: 7," in text
    assert "7.0" not in text


def test_empty_negative_prompt_line_is_omitted():
    text = infotext.build({"prompt": "x", "steps": 1, "seed": 0})
    assert "Negative prompt" not in text


# ---------------------------------------------------------------------------
# edge cases
# ---------------------------------------------------------------------------
def test_multiline_prompts_survive():
    parsed = infotext.parse("line one\nline two\nNegative prompt: bad\nSteps: 1, Seed: 2, CFG scale: 3")
    assert parsed["prompt"] == "line one\nline two"
    assert parsed["negative_prompt"] == "bad"


def test_a_bare_prompt_with_no_parameters_parses():
    parsed = infotext.parse("just a prompt")
    assert parsed["prompt"] == "just a prompt"
    assert parsed["negative_prompt"] == ""


def test_empty_input_does_not_raise():
    assert infotext.parse("")["prompt"] == ""
    assert infotext.parse("   ")["prompt"] == ""


def test_unknown_keys_are_kept_rather_than_dropped():
    parsed = infotext.parse("p\nSteps: 1, Seed: 2, CFG scale: 3, Wildcard thing: yes")
    assert parsed["extra"]["Wildcard thing"] == "yes"


def test_quote_splitting_ignores_commas_inside_quotes():
    parts = infotext.split_pairs('A: 1, B: "x, y, z", C: 3')
    assert parts == ["A: 1", "B: x, y, z", "C: 3"]
