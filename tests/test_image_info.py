"""``POST /api/image_info``: reading metadata back out of a dropped image.

No GPU and no worker: the route parses in-process, so a worker-less app is
enough to exercise the whole path.
"""

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from lunar.server import image_info
from lunar.server.app import create_app

INFOTEXT = (
    "a cat sitting on a fence\n"
    "Negative prompt: dog, blurry\n"
    "Steps: 20, Sampler: Euler a, Schedule type: SGM Uniform, CFG scale: 5, "
    "Seed: 12345, Size: 512x768, Model: someModel, Clip skip: 2"
)


@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def _png(text_chunks: dict[str, str] | None = None, size=(64, 48)) -> bytes:
    meta = PngInfo()
    for key, value in (text_chunks or {}).items():
        meta.add_text(key, value)
    buffer = io.BytesIO()
    Image.new("RGB", size, (30, 20, 10)).save(buffer, format="PNG", pnginfo=meta)
    return buffer.getvalue()


def _jpeg_with_user_comment(text: str, order: str = "utf-16-be") -> bytes:
    """A JPEG carrying `text` in EXIF UserComment, prefix and all."""
    payload = b"UNICODE\x00" + text.encode(order)
    img = Image.new("RGB", (32, 32), (60, 50, 40))
    exif = img.getexif()
    exif.get_ifd(0x8769)[0x9286] = payload
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", exif=exif.tobytes())
    return buffer.getvalue()


def _post(client, data: bytes):
    return client.post(
        "/api/image_info", content=data, headers={"Content-Type": "application/octet-stream"}
    )


# ---------------------------------------------------------------------------
# the happy paths
# ---------------------------------------------------------------------------
def test_png_parameters_chunk(client):
    response = _post(client, _png({"parameters": INFOTEXT}))
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["infotext"] == INFOTEXT
    assert body["width"] == 64 and body["height"] == 48
    assert body["format"] == "PNG"
    assert body["params"]["steps"] == 20
    assert body["params"]["seed"] == 12345
    assert body["other"] == []


@pytest.mark.parametrize("order", ["utf-16-be", "utf-16-le"])
def test_jpeg_exif_user_comment_either_byte_order(client, order):
    response = _post(client, _jpeg_with_user_comment(INFOTEXT, order))
    assert response.status_code == 200
    body = response.json()
    assert body["format"] == "JPEG"
    assert body["infotext"].startswith("a cat sitting on a fence")
    assert body["params"]["cfg_scale"] == 5


def test_ascii_prefixed_user_comment_is_decoded():
    assert image_info._decode_user_comment(b"ASCII\x00\x00\x00hello") == "hello"


# ---------------------------------------------------------------------------
# images that hold something else, or nothing
# ---------------------------------------------------------------------------
def test_comfy_workflow_is_named_not_parsed(client):
    graph = json.dumps({"1": {"class_type": "KSampler"}})
    response = _post(client, _png({"workflow": graph, "prompt": graph}))
    assert response.status_code == 200
    body = response.json()
    assert body["infotext"] is None
    assert body["params"] is None
    assert body["other"] == ["ComfyUI workflow"]


def test_plain_image_reports_nothing(client):
    response = _post(client, _png())
    body = response.json()
    assert body["infotext"] is None and body["params"] is None
    assert body["other"] == []


def test_novelai_comment_is_named(client):
    blob = json.dumps({"Software": "NovelAI", "steps": 28})
    response = _post(client, _png({"Comment": blob, "Software": "NovelAI"}))
    body = response.json()
    assert body["infotext"] is None
    assert "NovelAI metadata" in body["other"]


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------
def test_non_image_bytes_are_rejected(client):
    response = _post(client, b"this is not an image, it is a sentence")
    assert response.status_code == 400
    assert "image" in response.json()["detail"]


def test_empty_body_is_rejected(client):
    response = _post(client, b"")
    assert response.status_code == 400


def test_oversize_is_rejected(client, monkeypatch):
    monkeypatch.setattr(image_info, "MAX_BYTES", 128)
    response = _post(client, _png({"parameters": INFOTEXT}))
    assert response.status_code == 413
