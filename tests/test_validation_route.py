"""GET /api/validation/loras: the Validation tab's folder scan.

Tiny fake files in a tmp folder; nothing under models/ is read.
"""

import os
import time

import pytest
from fastapi.testclient import TestClient

from lunar.server import validation as validation_module
from lunar.server.app import create_app


@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


@pytest.fixture
def local_client(monkeypatch):
    from lunar.server import api

    monkeypatch.setattr(api, "_is_local", lambda request: True)
    with TestClient(create_app(start_worker=False)) as local:
        yield local


def touch(path, data=b"lora"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_a_non_local_client_is_refused(client, tmp_path):
    response = client.get("/api/validation/loras", params={"folder": str(tmp_path)})
    # TestClient's client host is "testclient", which is not localhost.
    assert response.status_code == 403


def test_a_missing_folder_is_a_400(local_client, tmp_path):
    response = local_client.get(
        "/api/validation/loras", params={"folder": str(tmp_path / "nope")}
    )
    assert response.status_code == 400
    assert "detail" in response.json()


def test_no_folder_is_a_400(local_client):
    assert local_client.get("/api/validation/loras").status_code == 400


def test_a_file_is_not_a_folder(local_client, tmp_path):
    file = touch(tmp_path / "one.safetensors")
    response = local_client.get("/api/validation/loras", params={"folder": str(file)})
    assert response.status_code == 400


def test_the_scan_is_recursive_sorted_and_typed(local_client, tmp_path):
    touch(tmp_path / "beta.safetensors", b"12345")
    touch(tmp_path / "Alpha.pt")
    touch(tmp_path / "sub" / "deep" / "gamma.ckpt")
    touch(tmp_path / "sub" / "notes.txt")
    touch(tmp_path / "sub" / "image.png")

    response = local_client.get(
        "/api/validation/loras", params={"folder": str(tmp_path)}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["folder"] == str(tmp_path.resolve())
    names = [entry["name"] for entry in body["loras"]]
    assert names == ["Alpha", "beta", "sub/deep/gamma"]

    beta = body["loras"][1]
    assert beta["size"] == 5
    assert os.path.isabs(beta["path"])
    assert beta["path"].endswith("beta.safetensors")
    assert abs(beta["mtime"] - time.time()) < 3600


def test_the_listing_is_capped(local_client, tmp_path, monkeypatch):
    monkeypatch.setattr(validation_module, "MAX_ENTRIES", 3)
    for index in range(5):
        touch(tmp_path / f"lora{index}.safetensors")
    body = local_client.get(
        "/api/validation/loras", params={"folder": str(tmp_path)}
    ).json()
    assert [entry["name"] for entry in body["loras"]] == ["lora0", "lora1", "lora2"]


def test_the_cap_is_two_thousand():
    assert validation_module.MAX_ENTRIES == 2000


def test_a_relative_folder_is_refused():
    with pytest.raises(validation_module.FolderError):
        validation_module.scan_folder("models/lora")


def test_a_lora_folder_on_a_plot_is_refused_off_this_machine(client, tmp_path):
    payload = {
        "mode": "txt2img",
        "request": {"prompt": "a cat", "steps": 20},
        "x": {"type": "steps", "values": "10, 20"},
        "y": {"type": "none", "values": ""},
        "z": {"type": "none", "values": ""},
        "options": {"lora_folder": str(tmp_path)},
    }
    response = client.post("/api/xyz", json=payload)
    # TestClient's client host is "testclient", which is not localhost.
    assert response.status_code == 403
