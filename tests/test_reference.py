"""The character reference: the request, its infotext, and the attention maths.

CPU only and tiny tensors. No model, no worker, and ComfyUI's attention is
replaced by a stand-in.
"""

import base64
import dataclasses
import io
import sys
import types

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from lunar.engine import pipeline
from lunar.engine.reference import Reference, detail_mask, isolate_subject
from lunar.server import jobs
from lunar.server.app import create_app


def picture(size=(8, 8)):
    out = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


# ---------------------------------------------------------------------------
# the route
# ---------------------------------------------------------------------------
@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        queue = jobs.JobQueue(runner=lambda job: {"status": "completed"}, limit=8)
        test_client.app.state.jobs = queue
        test_client.app.state.worker = types.SimpleNamespace(stop=lambda *a, **k: None)
        test_client.queue = queue
        yield test_client


def test_the_reference_reaches_the_job(client):
    body = {"prompt": "fox", "reference_image": picture(), "reference_box": [0.1, 0.2, 0.5, 0.6]}
    response = client.post("/api/txt2img", json=body)
    assert response.status_code == 200, response.text
    params = client.queue.get(response.json()["job_id"]).params
    assert not params["reference_image"].startswith("data:")
    known = {f.name for f in dataclasses.fields(pipeline.Txt2ImgRequest)}
    assert {key for key in params if key.startswith("reference_")} <= known


@pytest.mark.parametrize(
    "extra, status",
    [
        ({"reference_image": "data:image/png;base64,AAAA"}, 400),
        ({"reference_box": [0.5, 0.1, 0.2, 0.9]}, 422),
        ({"reference_box": [0, 0, 1, 1.1]}, 422),
        ({"reference_character": 1.5}, 422),
        ({"reference_start": 0.9}, 422),
        ({"reference_medium": "a, Seed: 1"}, 422),
    ],
)
def test_bad_input_is_refused(client, extra, status):
    assert client.post("/api/txt2img", json={"prompt": "fox", **extra}).status_code == status


# ---------------------------------------------------------------------------
# the infotext
# ---------------------------------------------------------------------------
def test_the_infotext_has_the_settings_and_not_the_picture():
    assert pipeline._reference_infotext(pipeline.Txt2ImgRequest(prompt="fox")) == ""
    request = pipeline.Txt2ImgRequest(
        prompt="fox",
        reference_image="SECRET",
        reference_detail=0.9,
        reference_box=(0.1, 0.2, 0.5, 0.6),
    )
    text = pipeline._reference_infotext(request)
    assert "Reference character: 0.95" in text
    assert "Reference mode: Fixed" in text
    assert "SECRET" not in text and "SECRET" not in repr(request)


# ---------------------------------------------------------------------------
# the sampler side
# ---------------------------------------------------------------------------
@pytest.fixture
def attention(monkeypatch):
    """Plain attention in place of ComfyUI's, whose import wants a device."""

    def plain(q, k, v, heads, *args, **kwargs):
        return (q @ k.transpose(1, 2)).softmax(-1) @ v

    stub = types.ModuleType("comfy.ldm.modules.attention")
    stub.optimized_attention = plain
    for name in ("comfy", "comfy.ldm", "comfy.ldm.modules"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "comfy.ldm.modules.attention", stub)


def adapter(shape, sigmas, **settings):
    request = pipeline.Txt2ImgRequest(prompt="fox", **settings)
    return Reference(torch.randn(shape), request, torch.tensor(sigmas))


def tokens(height, width):
    return torch.randn(1, height * width, 8)


@pytest.mark.parametrize("latent", [(128, 96), (126, 90), (101, 63)])
def test_layout_takes_a_reference_of_any_size(attention, latent):
    """A boxed picture's sides divide by 8 pixels, not by the UNet's 32."""
    ref = adapter((1, 4, *latent), [5.0, 0.0], reference_character=0, reference_style=0)
    ref.ramp, ref.spatial, ref.transfer = 1.0, 0.3, 0.0
    ref.target_size = (128, 128)
    ref.weights = torch.ones(1, 1, 1)
    where = {"n_heads": 1, "block": ("output", 0), "block_index": 0}
    source = tokens(-(-latent[0] // 4), -(-latent[1] // 4))
    ref.writing = True
    ref.attend(source, source, source, where)
    ref.writing = False
    target = tokens(32, 32)
    out = ref.attend(target, target, target, where)
    assert out.shape == target.shape
    ref.bank.clear()
    assert not torch.equal(out, ref.attend(target, target, target, where))


def test_the_reference_waits_for_its_start_and_leaves_nothing_behind():
    calls = []
    ref = adapter((1, 4, 8, 8), [4.0, 3.0, 2.0, 1.0, 0.0], reference_start=0.5)

    def model(x, t, **c):
        calls.append(len(x))
        ref.bank["seen"] = True
        return x

    def step(sigma):
        calls.clear()
        x = torch.randn(2, 4, 8, 8)
        args = {"input": x, "timestep": torch.full((2,), sigma), "cond_or_uncond": [0, 1]}
        return ref.run(model, {**args, "c": {"transformer_options": {}}})

    assert step(4.0).shape == (2, 4, 8, 8)
    assert calls == [2]  # too early: the plain pass only
    step(2.0)
    assert calls == [1, 2]  # the picture first, then the image
    assert ref.bank == {} and ref.writing is False


def test_a_boxed_subject_is_cut_from_a_plain_background():
    image = Image.new("RGBA", (96, 96), (250, 250, 250, 255))
    image.paste((20, 60, 200, 255), (30, 30, 66, 66))
    cut = isolate_subject(image)
    assert cut.getpixel((2, 2))[3] == 0 and cut.getpixel((48, 48))[3] == 255
    mask = detail_mask(cut, (0.3, 0.3, 0.7, 0.7), torch.zeros(1, 4, 12, 12))
    assert mask.shape == (1, 1, 12, 12)
    assert mask[0, 0, 6, 6] > 0.5 > 0.05 > mask[0, 0, 0, 0]
