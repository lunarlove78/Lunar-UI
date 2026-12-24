"""The dataset image operations (/api/imageops), on throwaway images only.

The app is a bare FastAPI with just this router, so nothing else (worker,
image browser) starts. One test checks that create_app registers it.
"""

import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from lunar.server import imageops as imageops_routes
from lunar.tagger import files

LOCAL = ("127.0.0.1", 50000)


def make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(imageops_routes.router)
    return app


@pytest.fixture
def client():
    with TestClient(make_app(), client=LOCAL) as test_client:
        yield test_client


def write_image(path: Path, size=(40, 30), color=(200, 30, 30), fmt=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format=fmt)
    return path


def subset(tmp_path: Path) -> Path:
    """One numbered folder. Requests name the folder above it, as in Train."""
    root = tmp_path / "set" / "1_x"
    root.mkdir(parents=True)
    return root


def box(left, top, right, bottom):
    return {"left": left, "top": top, "right": right, "bottom": bottom}


# ---------------------------------------------------------------------------
# registration and locality
# ---------------------------------------------------------------------------
def test_create_app_registers_the_router():
    from lunar.server.app import create_app

    schema = create_app(start_worker=False).openapi()
    assert "/api/imageops/list" in schema["paths"]
    assert "/api/imageops/thumb" in schema["paths"]


@pytest.mark.parametrize(
    "method,url,body",
    [
        ("post", "/api/imageops/list", {"dir": "."}),
        ("post", "/api/imageops/delete", {"dir": ".", "rels": ["1_x/a.png"]}),
        ("post", "/api/imageops/captions", {"dir": ".", "rels": ["1_x/a.png"]}),
        ("get", "/api/imageops/file?dir=.&rel=a.png", None),
        ("get", "/api/imageops/thumb?dir=.&rel=a.png", None),
    ],
)
def test_non_local_client_is_refused(tmp_path, method, url, body):
    with TestClient(make_app(), client=("10.0.0.9", 50000)) as remote:
        call = getattr(remote, method)
        response = call(url, json=body) if body is not None else call(url)
    assert response.status_code == 403


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------
def test_list_takes_the_numbered_folders_only_in_natural_order(client, tmp_path):
    root = tmp_path / "data"
    write_image(root / "2_b" / "img10.png", (10, 20))
    write_image(root / "2_b" / "img2.png", (30, 40))
    write_image(root / "1_a" / "a.jpg", (16, 8))
    for skipped in ("loose.png", "plain/x.png", "0_zero/x.png", "1_a/deep/x.png", ".hidden/x.png"):
        write_image(root / skipped)
    (root / "3_empty").mkdir()

    body = client.post("/api/imageops/list", json={"dir": str(root)}).json()
    assert [item["rel"] for item in body["images"]] == ["1_a/a.jpg", "2_b/img2.png", "2_b/img10.png"]
    entry = body["images"][1]
    assert (entry["width"], entry["height"], entry["name"]) == (30, 40, "img2.png")
    assert entry["size"] == (root / "2_b" / "img2.png").stat().st_size
    assert entry["mtime"] > 0


def test_list_says_how_to_name_the_folders(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    inside = client.post("/api/imageops/list", json={"dir": str(root)})
    assert inside.status_code == 400 and str(root.parent) in inside.json()["detail"]
    plain = client.post("/api/imageops/list", json={"dir": str(tmp_path)})
    assert plain.status_code == 400 and "1_mychar" in plain.json()["detail"]


def test_a_png_is_sized_without_decoding_it(tmp_path, monkeypatch):
    path = write_image(tmp_path / "a.png", (50, 20))
    from PIL import PngImagePlugin

    def boom(self):
        raise AssertionError("the pixels were read")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", boom)
    assert (files.header(path).width, files.header(path).height) == (50, 20)


def test_a_header_is_read_again_once_the_file_changes(tmp_path):
    path = write_image(tmp_path / "a.png", (50, 20))
    assert files.header(path).width == 50
    write_image(path, (70, 200))
    assert files.header(path).width == 70


def test_a_sideways_photo_is_listed_and_thumbnailed_upright(client, tmp_path):
    import io

    root = subset(tmp_path)
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (400, 200)).save(root / "a.jpg", exif=exif)
    body = client.post("/api/imageops/list", json={"dir": str(root.parent)}).json()
    assert (body["images"][0]["width"], body["images"][0]["height"]) == (200, 400)
    params = {"dir": str(root.parent), "rel": "1_x/a.jpg", "size": 64, "v": "1"}
    thumb = client.get("/api/imageops/thumb", params=params)
    assert "max-age" in thumb.headers["cache-control"]
    with Image.open(io.BytesIO(thumb.content)) as img:
        assert img.size == (32, 64)


def test_edits_drop_only_that_images_training_cache(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    write_image(root / "a_1.png")
    mine = root / "a_0040x0030_sdxl.npz"
    others = [root / "a_1_0040x0030_sdxl.npz", root / "a.npz", root / "a_mask.npz"]
    for path in (mine, *others):
        path.write_bytes(b"x")
    client.post("/api/imageops/flip", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    assert not mine.exists() and all(path.exists() for path in others)


def test_deleting_keeps_a_caption_another_image_shares(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    write_image(root / "a.jpg")
    (root / "a.txt").write_text("cat")
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    assert (root / "a.txt").exists()
    client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.jpg"]})
    assert not (root / "a.txt").exists()


def test_list_rejects_a_missing_folder(client, tmp_path):
    response = client.post("/api/imageops/list", json={"dir": str(tmp_path / "nope")})
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# bucket crop
# ---------------------------------------------------------------------------
def test_bucket_crop_writes_the_exact_size_and_replaces_the_file(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png", (100, 80))
    body = client.post(
        "/api/imageops/bucket-crop",
        json={
            "dir": str(root.parent),
            "rel": "1_x/a.png",
            "box": box(10.3, 5.7, 90.2, 75.4),
            "width": 64,
            "height": 48,
        },
    )
    assert body.status_code == 200, body.text
    assert (body.json()["width"], body.json()["height"]) == (64, 48)
    with Image.open(root / "a.png") as img:
        assert img.size == (64, 48) and img.format == "PNG"
    assert [p.name for p in root.iterdir()] == ["a.png"]  # no temp file left


def test_bucket_crop_tolerates_rounding_but_refuses_a_box_outside(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.jpg", (100, 80))
    ok = client.post(
        "/api/imageops/bucket-crop",
        json={"dir": str(root.parent), "rel": "1_x/a.jpg", "box": box(-0.4, 0, 100.4, 80.3),
              "width": 50, "height": 40},
    )
    assert ok.status_code == 200, ok.text
    with Image.open(root / "a.jpg") as img:
        assert img.size == (50, 40) and img.format == "JPEG"
    bad = client.post(
        "/api/imageops/bucket-crop",
        json={"dir": str(root.parent), "rel": "1_x/a.jpg", "box": box(0, 0, 60, 40),
              "width": 10, "height": 10},
    )
    assert bad.status_code == 400 and "outside" in bad.json()["detail"]


# ---------------------------------------------------------------------------
# edits
# ---------------------------------------------------------------------------
def test_crop_cuts_the_box_in_place_and_as_a_copy(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png", (100, 80))
    (root / "a.txt").write_text("cat, dog")
    response = client.post(
        "/api/imageops/crop",
        json={"dir": str(root.parent), "rel": "1_x/a.png", "box": box(10, 20, 60, 50), "duplicate": True},
    )
    assert response.json() == {"rel": "1_x/a_1.png"}
    with Image.open(root / "a_1.png") as img:
        assert img.size == (50, 30)
    with Image.open(root / "a.png") as img:
        assert img.size == (100, 80)
    assert (root / "a_1.txt").read_text() == "cat, dog"

    response = client.post(
        "/api/imageops/crop",
        json={"dir": str(root.parent), "rel": "1_x/a.png", "box": box(0, 0, 40, 40)},
    )
    assert response.json() == {"rel": "1_x/a.png"}
    with Image.open(root / "a.png") as img:
        assert img.size == (40, 40)


def test_flip_mirrors_the_pixels(client, tmp_path):
    root = subset(tmp_path)
    img = Image.new("RGB", (4, 2), (0, 0, 0))
    img.putpixel((0, 0), (255, 255, 255))
    img.save(root / "a.png")
    response = client.post("/api/imageops/flip", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    assert response.json() == {"rels": ["1_x/a.png"]}
    with Image.open(root / "a.png") as out:
        assert out.getpixel((3, 0)) == (255, 255, 255)
        assert out.getpixel((0, 0)) == (0, 0, 0)

    dup = client.post(
        "/api/imageops/flip", json={"dir": str(root.parent), "rels": ["1_x/a.png"], "duplicate": True}
    )
    assert dup.json() == {"rels": ["1_x/a_1.png"]}
    with Image.open(root / "a_1.png") as out:
        assert out.getpixel((0, 0)) == (255, 255, 255)


def test_duplicate_numbers_copies_and_copies_the_caption(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    (root / "a.txt").write_text("cat")
    (root / "a_2.txt").write_text("someone else's caption")
    names = []
    for _ in range(3):
        names += client.post(
            "/api/imageops/duplicate", json={"dir": str(root.parent), "rels": ["1_x/a.png"]}
        ).json()["rels"]
    # a_2 is taken by a stray caption, so it is skipped
    assert names == ["1_x/a_1.png", "1_x/a_3.png", "1_x/a_4.png"]
    assert (root / "a_1.txt").read_text() == "cat"
    assert (root / "a_2.txt").read_text() == "someone else's caption"
    again = client.post(
        "/api/imageops/duplicate", json={"dir": str(root.parent), "rels": ["1_x/a_1.png"]}
    ).json()
    assert again == {"rels": ["1_x/a_1_1.png"]}


def test_delete_removes_the_image_and_its_caption(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    write_image(root / "b.png")
    (root / "a.txt").write_text("cat")
    response = client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/a.png"]})
    assert response.json() == {"deleted": 1, "undo": "delete"}
    assert not (root / "a.png").exists() and not (root / "a.txt").exists()
    assert (root / "b.png").exists()


# ---------------------------------------------------------------------------
# path safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rel", ["..\\outside.png", "../outside.png", "1_x/../../outside.png", "1_x/notes.txt", "1_x/missing.png",
            "loose.png", "plain/p.png", "1_x/deep/d.png"]
)
def test_bad_paths_are_refused(client, tmp_path, rel):
    root = subset(tmp_path)
    write_image(tmp_path / "outside.png")
    others = [write_image(root.parent / "loose.png"), write_image(root.parent / "plain" / "p.png"),
              write_image(root / "deep" / "d.png")]
    (root / "notes.txt").write_text("x")
    response = client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": [rel]})
    assert response.status_code == 400
    assert (tmp_path / "outside.png").exists()
    assert (root / "notes.txt").exists() and all(path.exists() for path in others)


def test_absolute_paths_are_refused(client, tmp_path):
    root = subset(tmp_path)
    target = write_image(root / "a.png")
    for rel in (str(target), "/1_x/a.png", "\\1_x\\a.png"):
        response = client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": [rel]})
        assert response.status_code == 400, rel
    assert target.exists()


def test_symlink_escape_is_refused(client, tmp_path):
    root = subset(tmp_path)
    outside = write_image(tmp_path / "outside.png")
    link = root / "link.png"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks here")
    response = client.post("/api/imageops/delete", json={"dir": str(root.parent), "rels": ["1_x/link.png"]})
    assert response.status_code == 400
    assert outside.exists()
    served = client.get("/api/imageops/file", params={"dir": str(root.parent), "rel": "1_x/link.png"})
    assert served.status_code == 400


# ---------------------------------------------------------------------------
# captions
# ---------------------------------------------------------------------------
def test_captions_add_and_remove_with_loose_matching(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    write_image(root / "b.png")
    write_image(root / "c.png")
    (root / "a.txt").write_text("1girl, Long_Hair,  blue eyes")
    (root / "b.txt").write_text("smile,blue_eyes")
    response = client.post(
        "/api/imageops/captions",
        json={
            "dir": str(root.parent),
            "rels": ["1_x/a.png", "1_x/b.png", "1_x/c.png"],
            "add": ["blue eyes", "solo"],
            "remove": ["long hair"],
        },
    )
    assert response.json() == {"changed": 3}
    assert (root / "a.txt").read_text() == "1girl, blue eyes, solo"
    assert (root / "b.txt").read_text() == "smile, blue_eyes, solo"
    assert (root / "c.txt").read_text() == "blue eyes, solo"


def test_captions_do_not_rewrite_unchanged_files(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    write_image(root / "b.png")
    caption = root / "a.txt"
    caption.write_text("cat,dog")
    os.utime(caption, (1_000_000, 1_000_000))
    response = client.post(
        "/api/imageops/captions",
        json={"dir": str(root.parent), "rels": ["1_x/a.png"], "add": ["Cat"], "remove": ["bird"]},
    )
    assert response.json() == {"changed": 0}
    response = client.post(
        "/api/imageops/captions",
        json={"dir": str(root.parent), "rels": ["1_x/b.png"], "remove": ["bird"]},
    )
    assert response.json() == {"changed": 0}
    assert caption.read_text() == "cat,dog"
    assert caption.stat().st_mtime == 1_000_000
    assert not (root / "b.txt").exists()


# ---------------------------------------------------------------------------
# serving
# ---------------------------------------------------------------------------
def test_thumb_and_file_follow_edits(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png", (200, 100))
    params = {"dir": str(root.parent), "rel": "1_x/a.png", "size": 64}
    first = client.get("/api/imageops/thumb", params=params)
    assert first.status_code == 200
    assert first.headers["content-type"] == "image/jpeg"
    assert first.headers["cache-control"] == "no-cache"
    client.post(
        "/api/imageops/crop",
        json={"dir": str(root.parent), "rel": "1_x/a.png", "box": box(0, 0, 50, 100)},
    )
    os.utime(root / "a.png", (2_000_000, 2_000_000))
    second = client.get("/api/imageops/thumb", params=params)
    import io

    with Image.open(io.BytesIO(first.content)) as a, Image.open(io.BytesIO(second.content)) as b:
        assert a.size == (64, 32)
        assert b.size == (32, 64)
    full = client.get("/api/imageops/file", params={"dir": str(root.parent), "rel": "1_x/a.png"})
    assert full.status_code == 200 and full.headers["cache-control"] == "no-cache"
    assert full.content == (root / "a.png").read_bytes()


# ---------------------------------------------------------------------------
# flip up/down and rotate
# ---------------------------------------------------------------------------
def test_flip_vertical_mirrors_top_to_bottom(client, tmp_path):
    root = subset(tmp_path)
    img = Image.new("RGB", (4, 2))
    img.putpixel((0, 0), (255, 255, 255))
    img.save(root / "a.png")
    client.post(
        "/api/imageops/flip", json={"dir": str(root.parent), "rels": ["1_x/a.png"], "vertical": True}
    )
    with Image.open(root / "a.png") as out:
        assert out.getpixel((0, 1)) == (255, 255, 255)
        assert out.getpixel((3, 0)) == (0, 0, 0)


@pytest.mark.parametrize(
    "degrees, size, spot",
    [(90, (2, 4), (1, 0)), (-90, (2, 4), (0, 3)), (180, (4, 2), (3, 1)), (450, (2, 4), (1, 0))],
)
def test_quarter_turns_are_clockwise_and_exact_and_undo(client, tmp_path, degrees, size, spot):
    root = subset(tmp_path)
    img = Image.new("RGB", (4, 2))
    img.putpixel((0, 0), (255, 255, 255))
    img.save(root / "a.png")
    before = (root / "a.png").read_bytes()
    body = {"dir": str(root.parent), "rels": ["1_x/a.png"], "degrees": degrees}
    assert client.post("/api/imageops/rotate", json=body).json() == {"rels": ["1_x/a.png"]}
    with Image.open(root / "a.png") as out:
        assert out.size == size
        assert out.getpixel(spot) == (255, 255, 255)
    undone = client.post("/api/imageops/undo", json={"dir": str(root.parent)}).json()
    assert undone["action"] == "rotate"
    assert (root / "a.png").read_bytes() == before


@pytest.mark.parametrize("size", [(200, 120), (120, 200), (150, 150), (300, 60)])
@pytest.mark.parametrize("degrees", [1, 5, 45, 60, 89, 100, 200, -5, -135])
def test_other_angles_leave_no_empty_corner(client, tmp_path, size, degrees):
    root = subset(tmp_path)
    write_image(root / "a.png", size, (255, 255, 255))
    body = {"dir": str(root.parent), "rels": ["1_x/a.png"], "degrees": degrees}
    assert client.post("/api/imageops/rotate", json=body).status_code == 200
    with Image.open(root / "a.png") as out:
        assert out.convert("L").getextrema() == (255, 255)
        assert min(out.size) >= 20


def test_a_small_turn_keeps_most_of_the_image(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png", (1000, 1000))
    client.post("/api/imageops/rotate", json={"dir": str(root.parent), "rels": ["1_x/a.png"], "degrees": 5})
    with Image.open(root / "a.png") as out:
        assert 910 <= out.width <= 925


def test_rotate_by_nothing_is_refused(client, tmp_path):
    root = subset(tmp_path)
    write_image(root / "a.png")
    body = {"dir": str(root.parent), "rels": ["1_x/a.png"], "degrees": 360}
    assert client.post("/api/imageops/rotate", json=body).status_code == 400
