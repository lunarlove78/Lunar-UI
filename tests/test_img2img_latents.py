"""Img2img batching and masked fills for image and one-frame video VAEs."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from lunar.engine import img2img_ops as ops, noise, pipeline


@pytest.mark.parametrize("channels,frames", [(4, None), (16, 1)])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize(
    "fill", [None, ops.FILL_ORIGINAL, ops.FILL_LATENT_NOTHING, ops.FILL_LATENT_NOISE]
)
def test_img2img_preserves_latent_axes(monkeypatch, channels, frames, batch_size, fill):
    torch = pytest.importorskip("torch")
    mm = ModuleType("comfy.model_management")
    mm.intermediate_device = lambda: torch.device("cpu")
    comfy = ModuleType("comfy")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)

    shape = (1, channels) + (() if frames is None else (frames,)) + (4, 8)
    encoded = torch.arange(channels * 4 * 8, dtype=torch.float32).reshape(shape) + 1
    monkeypatch.setattr(pipeline, "_vae_pass", lambda *_args: encoded.clone())
    mask = Image.new("L", (64, 32), 0)
    mask.paste(255, (32, 0, 64, 32))
    request = pipeline.Img2ImgRequest(
        init_image=Image.new("RGB", (64, 32)),
        width=64,
        height=32,
        batch_size=batch_size,
        mask=mask if fill is not None else None,
        mask_blur=0,
        inpainting_fill=fill if fill is not None else ops.FILL_ORIGINAL,
    )
    spec = noise.SeedSpec(seed=1234).resolved()
    result = pipeline._img2img_start(request, SimpleNamespace(vae=object()), spec)
    latent = result["latent"]
    assert tuple(latent.shape) == (batch_size, *shape[1:])
    expected = encoded.repeat((batch_size,) + (1,) * (encoded.ndim - 1))

    if fill is None:
        assert result["noise_mask"] is None
        assert torch.equal(latent, expected)
        return

    expected_mask_shape = (batch_size, 1) + (() if frames is None else (frames,)) + (32, 64)
    assert tuple(result["noise_mask"].shape) == expected_mask_shape
    assert torch.count_nonzero(result["noise_mask"][..., :32]) == 0
    assert torch.all(result["noise_mask"][..., 32:] == 1)
    assert torch.equal(latent[..., :4], expected[..., :4])
    if fill == ops.FILL_ORIGINAL:
        assert torch.equal(latent, expected)
    elif fill == ops.FILL_LATENT_NOTHING:
        assert torch.count_nonzero(latent[..., 4:]) == 0
    else:
        for index in range(batch_size):
            filler = torch.randn(
                shape, generator=torch.Generator().manual_seed(spec.seed + index)
            )
            assert torch.equal(latent[index:index + 1, ..., 4:], filler[..., 4:])
