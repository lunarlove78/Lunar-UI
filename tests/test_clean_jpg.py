"""Save as JPG from the Image Browser: pixels only, through a mocked dialog.

Everything lives under tmp_path. No native dialog ever opens: the dialog
function is replaced in every route test.
"""

import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageCms
from PIL.PngImagePlugin import PngInfo

from lunar.browser.scanner import BrowserService
from lunar.browser.store import BrowserStore
from lunar.server import api, cleanjpg, pickfolder

PARAMS = "a red fox\nNegative prompt: blurry\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 64x64"


def loaded_png(path, size=(16, 8), mode="RGB", colour=(200, 40, 40)):
    """A PNG carrying a prompt, EXIF (with a rotation) and a colour profile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new(mode, size, colour)
    info = PngInfo()
    info.add_text("parameters", PARAMS)
    info.add_text("Comment", "secret")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees when shown
    exif[0x010F] = "SecretCam"
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image.save(path, "PNG", pnginfo=info, exif=exif.tobytes(), icc_profile=icc)
    return path


def assert_clean(path):
    data = path.read_bytes()
    assert b"Exif" not in data
    assert b"ICC_PROFILE" not in data
    assert b"red fox" not in data and b"secret" not in data and b"SecretCam" not in data
    with Image.open(path) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        assert not image.getexif()
        assert "icc_profile" not in image.info
        assert "exif" not in image.info
        assert "comment" not in image.info
        return image.size, image.getpixel((image.width // 2, image.height // 2)), image.quantization


def test_the_copy_holds_only_pixels_at_quality_90(tmp_path):
    source = loaded_png(tmp_path / "in.png")
    target = cleanjpg.write_clean_jpg(source, tmp_path / "out" / "clean.jpg")
    size, pixel, tables = assert_clean(target)
    assert size == (8, 16)  # the EXIF rotation was applied before it was dropped
    assert all(abs(a - b) < 12 for a, b in zip(pixel, (200, 40, 40)))
    reference = io.BytesIO()
    Image.new("RGB", (8, 8)).save(reference, "JPEG", quality=90)
    with Image.open(reference) as expected:
        assert tables == expected.quantization


def test_transparency_is_flattened_onto_white(tmp_path):
    source = loaded_png(tmp_path / "in.png", mode="RGBA", colour=(0, 0, 0, 0))
    target = cleanjpg.write_clean_jpg(source, tmp_path / "clean.jpg")
    _size, pixel, _tables = assert_clean(target)
    assert all(channel > 245 for channel in pixel)


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "library"
    loaded_png(root / "fox.png")
    return root


@pytest.fixture
def make_client(tmp_path, library):
    services = []

    def build(host="127.0.0.1"):
        service = BrowserService(store=BrowserStore(tmp_path / "db" / f"{host}.db"),
                                 thumbs_dir=tmp_path / "thumbs")
        services.append(service)
        app = FastAPI()
        app.include_router(api.router)
        app.state.browser = service
        root = service.add_root(str(library))
        service.scan(root["id"])
        client = TestClient(app, client=(host, 50000))
        client.image_id = client.get("/api/browser/search", params={"q": "fox"}).json()["items"][0]["id"]
        return client

    yield build
    for service in services:
        service.stop(timeout=2.0)


def test_the_route_saves_where_the_dialog_points(make_client, monkeypatch, tmp_path, library):
    asked = []
    target = tmp_path / "picked" / "mine"
    monkeypatch.setattr(pickfolder, "_save_dialog",
                        lambda start, name: asked.append((start, name)) or str(target))
    client = make_client()
    original = (library / "fox.png").read_bytes()
    response = client.post(f"/api/browser/image/{client.image_id}/clean-jpg")
    assert response.status_code == 200, response.text
    written = target.with_name("mine.jpg")
    assert response.json() == {"path": str(written)}
    assert asked == [(str(library), "fox-clean.jpg")]
    assert_clean(written)
    assert (library / "fox.png").read_bytes() == original


def test_cancel_writes_nothing(make_client, monkeypatch, tmp_path):
    monkeypatch.setattr(pickfolder, "_save_dialog", lambda start, name: None)
    client = make_client()
    response = client.post(f"/api/browser/image/{client.image_id}/clean-jpg")
    assert response.json() == {"path": None}
    assert not list(tmp_path.rglob("*.jpg"))


def test_the_original_is_never_the_target(make_client, monkeypatch, tmp_path, library):
    source = library / "fox.jpg"
    Image.new("RGB", (4, 4)).save(source, "JPEG")
    monkeypatch.setattr(pickfolder, "_save_dialog", lambda start, name: str(source))
    client = make_client()
    client.post("/api/browser/rescan", json={})
    image_id = next(item["id"] for item in client.get("/api/browser/search", params={"q": "fox"}).json()["items"]
                    if item["name"] == "fox.jpg")
    before = source.read_bytes()
    response = client.post(f"/api/browser/image/{image_id}/clean-jpg")
    assert response.status_code == 400
    assert source.read_bytes() == before


def test_another_device_is_refused(make_client, monkeypatch):
    monkeypatch.setattr(pickfolder, "_save_dialog", lambda start, name: pytest.fail("dialog opened"))
    client = make_client(host="192.168.1.20")
    assert client.post(f"/api/browser/image/{client.image_id}/clean-jpg").status_code == 403


def test_one_dialog_at_a_time(make_client, monkeypatch):
    monkeypatch.setattr(pickfolder, "_save_dialog", lambda start, name: pytest.fail("dialog opened"))
    client = make_client()
    assert pickfolder._dialog_lock.acquire(blocking=False)
    try:
        assert client.post(f"/api/browser/image/{client.image_id}/clean-jpg").status_code == 409
    finally:
        pickfolder._dialog_lock.release()
