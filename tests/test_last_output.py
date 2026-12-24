"""GET /api/last-output: the newest image in the outputs folder, read back.

The outputs folder is redirected into a tmp_path for the duration, so a test
run never reads or writes the pictures on the machine it runs on.
"""

import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from lunar.server.app import create_app

INFOTEXT = "a lighthouse\nNegative prompt: fog\nSteps: 20, Sampler: Euler, CFG scale: 6, Seed: 7, Size: 64x64"


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    from lunar.server import api

    root = tmp_path / "outputs"
    root.mkdir()
    monkeypatch.setattr(api, "_outputs_root", lambda: root.resolve())
    return root


@pytest.fixture
def client(outputs):
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def picture(path, infotext: str | None = INFOTEXT, mtime: float | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = PngInfo()
    if infotext:
        meta.add_text("parameters", infotext)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PNG", pnginfo=meta)
    path.write_bytes(buffer.getvalue())
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_an_empty_outputs_folder_is_an_answer_not_an_error(client):
    body = client.get("/api/last-output")
    assert body.status_code == 200, body.text
    assert body.json() == {"ok": False}


def test_the_newest_image_in_the_newest_day_is_read(client, outputs):
    picture(outputs / "260101" / "t2i-260101-00001.png", "old one\nSteps: 5", mtime=3000)
    picture(outputs / "260102" / "t2i-260102-00001.png", "earlier\nSteps: 5", mtime=1000)
    picture(outputs / "260102" / "t2i-260102-00007.png", mtime=2000)

    body = client.get("/api/last-output").json()
    assert body["ok"] is True
    assert body["name"] == "t2i-260102-00007.png"
    assert body["params"]["prompt"] == "a lighthouse"
    assert body["params"]["seed"] == 7


def test_an_image_without_parameters_still_names_itself(client, outputs):
    picture(outputs / "260102" / "plain.png", infotext=None)

    body = client.get("/api/last-output").json()
    assert body["name"] == "plain.png"
    assert body["params"] is None


def test_an_old_per_tab_folder_and_a_loose_file_are_both_found(client, outputs):
    picture(outputs / "loose.png", "loose\nSteps: 5")
    assert client.get("/api/last-output").json()["name"] == "loose.png"

    picture(outputs / "251201" / "text2img" / "nested.png", "nested\nSteps: 5")
    assert client.get("/api/last-output").json()["name"] == "nested.png"


def test_files_that_are_not_images_are_ignored(client, outputs):
    (outputs / "260102").mkdir()
    (outputs / "260102" / "notes.txt").write_text("not a picture")

    assert client.get("/api/last-output").json() == {"ok": False}
