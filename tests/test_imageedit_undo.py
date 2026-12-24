"""Image Edit: one step of undo, and no file held open.

Throwaway images under tmp_path only, through a bare FastAPI with just the
imageops router.
"""

import shutil
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from lunar.server import imageops as imageops_routes
from lunar.tagger import files
from lunar.tagger.imageops import UNDO_DIR

LOCAL = ("127.0.0.1", 50000)
BOX = {"left": 0, "top": 0, "right": 20, "bottom": 10}


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(imageops_routes.router)
    with TestClient(app, client=LOCAL) as test_client:
        yield test_client


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "set" / "1_x"
    folder.mkdir(parents=True)
    for name, colour in (("a.png", (200, 30, 30)), ("b.png", (30, 200, 30))):
        image = Image.new("RGB", (40, 30), colour)
        image.paste((0, 0, 0), (0, 0, 10, 30))  # not symmetric, so a flip changes it
        image.save(folder / name)
        (folder / name).with_suffix(".txt").write_text(f"tag {name}", encoding="utf-8")
    return folder


def listing(client, folder):
    response = client.post("/api/imageops/list", json={"dir": str(folder.parent)})
    assert response.status_code == 200, response.text
    return response.json()


def names(folder):
    return sorted(p.name for p in folder.iterdir() if p.is_file())


def test_undo_brings_deleted_images_and_captions_back(client, root):
    before = (root / "a.png").read_bytes()
    assert client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.png"]}).status_code == 200
    assert "a.png" not in names(root)
    assert listing(client, root)["undo"] == "delete"
    response = client.post("/api/imageops/undo", json={"dir": str(root.parent)})
    assert response.json() == {"action": "delete", "rels": ["1_x/a.png"]}
    assert (root / "a.png").read_bytes() == before
    assert (root / "a.txt").read_text(encoding="utf-8") == "tag a.png"
    assert listing(client, root)["undo"] is None
    assert not (root.parent / UNDO_DIR).exists()


def test_undo_puts_back_an_in_place_crop_and_flip(client, root):
    for action, body in (("crop", {"rel": "1_x/a.png", "box": BOX}), ("flip", {"rels": ["1_x/a.png"]})):
        before = (root / "a.png").read_bytes()
        assert client.post(f"/api/imageops/{action}", json={"dir": str(root.parent), **body}).status_code == 200
        assert (root / "a.png").read_bytes() != before
        assert client.post("/api/imageops/undo", json={"dir": str(root.parent)}).status_code == 200
        assert (root / "a.png").read_bytes() == before


@pytest.mark.parametrize("action,body", [
    ("duplicate", {"rels": ["1_x/a.png", "1_x/b.png"]}),
    ("flip", {"rels": ["1_x/a.png"], "duplicate": True}),
    ("crop", {"rel": "1_x/a.png", "box": BOX, "duplicate": True}),
])
def test_undo_removes_the_copies_an_action_made(client, root, action, body):
    before = names(root)
    assert client.post(f"/api/imageops/{action}", json={"dir": str(root.parent), **body}).status_code == 200
    assert names(root) != before
    assert client.post("/api/imageops/undo", json={"dir": str(root.parent)}).status_code == 200
    assert names(root) == before


def test_only_the_last_action_can_be_undone(client, root):
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/b.png"]})
    assert client.post("/api/imageops/undo", json={"dir": str(root.parent)}).json()["rels"] == ["1_x/b.png"]
    response = client.post("/api/imageops/undo", json={"dir": str(root.parent)})
    assert response.status_code == 400 and "Nothing to undo" in response.text
    assert "a.png" not in names(root)


def test_a_refused_action_keeps_the_previous_undo(client, root):
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    bad = {"dir": str(root.parent), "rel": "1_x/b.png", "box": {"left": 5, "top": 5, "right": 5, "bottom": 5}}
    assert client.post("/api/imageops/crop", json=bad).status_code == 400
    assert listing(client, root)["undo"] == "delete"


def test_the_undo_copies_never_show_as_images(client, root):
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    assert [image["rel"] for image in listing(client, root)["images"]] == ["1_x/b.png"]
    assert [p.name for p in files.dataset_images(root.parent)] == ["b.png"]


def test_nothing_is_held_open_after_any_request(client, root, tmp_path):
    """After every route, the set folder can be renamed and deleted at once."""
    folder = root.parent
    steps = [
        ("post", "/api/imageops/list", {}),
        ("get", "/api/imageops/thumb", {"rel": "1_x/a.png", "size": 64}),
        ("get", "/api/imageops/file", {"rel": "1_x/a.png"}),
        ("post", "/api/imageops/crop", {"rel": "1_x/a.png", "box": BOX}),
        ("post", "/api/imageops/flip", {"rels": ["1_x/a.png"], "duplicate": True}),
        ("post", "/api/imageops/duplicate", {"rels": ["1_x/b.png"]}),
        ("post", "/api/imageops/delete", {"rels": ["1_x/b.png"]}),
        ("post", "/api/imageops/undo", {}),
    ]
    for n, (method, url, extra) in enumerate(steps):
        if method == "get":
            response = client.get(url, params={"dir": str(folder), **extra})
        else:
            response = client.post(url, json={"dir": str(folder), **extra})
        assert response.status_code == 200, (url, response.text)
        moved = tmp_path / f"moved{n}"
        folder.rename(moved)  # fails on Windows while any file inside is open
        folder = moved
    shutil.rmtree(folder)
    assert not folder.exists()


def test_undo_leaves_a_caption_written_since(client, root):
    body = {"dir": str(root.parent)}
    client.post("/api/imageops/flip", json={**body, "rels": ["1_x/a.png"]})
    (root / "a.txt").write_text("new tags", encoding="utf-8")
    client.post("/api/imageops/undo", json=body)
    assert (root / "a.txt").read_text(encoding="utf-8") == "new tags"
    client.post("/api/imageops/delete", json={**body, "rels": ["1_x/a.png"]})
    (root / "a.txt").write_text("newer", encoding="utf-8")
    client.post("/api/imageops/undo", json=body)
    assert (root / "a.txt").read_text(encoding="utf-8") == "newer"


def test_the_last_image_can_be_deleted_and_brought_back(client, root):
    both = ["1_x/a.png", "1_x/b.png"]
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": both})
    assert listing(client, root) == {"dir": str(root.parent), "images": [], "undo": "delete"}
    client.post("/api/imageops/undo", json={"dir": str(root.parent)})
    assert [image["rel"] for image in listing(client, root)["images"]] == both


def test_the_undo_folder_holds_nothing_that_looks_like_an_image(client, root):
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    kept = [p.suffix for p in (root.parent / UNDO_DIR).iterdir()]
    assert not set(kept) & files.IMAGE_EXTENSIONS
