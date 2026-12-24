"""The Image Browser's index, its search, and the routes over it.

Everything lives under tmp_path: the database, the thumbnails and the images
themselves. No real folder is scanned, and ``data/browser`` is never written.
"""

import json
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from lunar.browser import thumbs
from lunar.browser.scanner import BrowserService
from lunar.browser.store import BrowserStore, fts_query
from lunar.server import api


def write_png(path, text_chunks=None, colour=(30, 30, 40), size=(8, 8)):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, colour)
    info = PngInfo()
    for key, value in (text_chunks or {}).items():
        info.add_text(key, value)
    image.save(path, "PNG", pnginfo=info)
    return path


def infotext(prompt, negative="", model="lunarMix_v3", seed=1):
    return (
        f"{prompt}\n"
        f"Negative prompt: {negative}\n"
        f"Steps: 20, Sampler: Euler, CFG scale: 7, Seed: {seed}, "
        f"Size: 64x64, Model: {model}"
    )


@pytest.fixture
def service(tmp_path):
    """A service with its own database and thumbs folder, threads not started."""
    store = BrowserStore(tmp_path / "db" / "index.db")
    svc = BrowserService(store=store, thumbs_dir=tmp_path / "thumbs")
    try:
        yield svc
    finally:
        svc.stop(timeout=2.0)


@pytest.fixture
def library(tmp_path):
    """A small folder of images with three different writers in it."""
    root = tmp_path / "library"
    write_png(root / "a.png", {"parameters": infotext("a red fox", "blurry", seed=1)})
    write_png(
        root / "sub" / "b.png",
        {"parameters": infotext("a blue whale", model="otherMix", seed=2)},
    )
    write_png(
        root / "c.png",
        {"prompt": json.dumps(
            {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "a green frog"}},
             "2": {"class_type": "KSampler", "inputs": {"seed": 3, "positive": ["1", 0]}}}
        )},
    )
    write_png(root / "plain.png")
    (root / "notes.md").write_text("not an image", encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# scanning
# ---------------------------------------------------------------------------
def test_a_scan_indexes_every_image_and_nothing_else(service, library):
    root = service.add_root(str(library))
    report = service.scan(root["id"])

    assert report["seen"] == 4
    assert report["parsed"] == 4
    total, items = service.store.search()
    assert total == 4
    assert {item["name"] for item in items} == {"a.png", "b.png", "c.png", "plain.png"}
    # A subfolder is walked, and its relpath keeps forward slashes on Windows.
    assert any(item["relpath"] == "sub/b.png" for item in items)


def test_a_second_scan_reparses_only_what_changed(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    assert service.scan(root["id"])["parsed"] == 0

    target = library / "a.png"
    time.sleep(0.01)
    write_png(target, {"parameters": infotext("a silver fox", seed=99)})
    report = service.scan(root["id"])

    assert report["parsed"] == 1
    total, items = service.store.search(q="silver")
    assert total == 1
    row = service.store.get(items[0]["id"])
    assert row["seed"] == 99


def test_a_completed_scan_drops_deleted_files_and_their_thumbs(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])

    _total, items = service.store.search(q="whale")
    row = service.store.get(items[0]["id"])
    thumb = service.thumb(row)
    assert thumb is not None and thumb.is_file()

    (library / "sub" / "b.png").unlink()
    service.scan(root["id"])

    assert service.store.get(row["id"]) is None
    assert not thumb.is_file()
    assert service.store.total() == 3


def test_an_aborted_scan_deletes_nothing(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    before = service.store.total()

    (library / "a.png").unlink()
    (library / "c.png").unlink()
    # An abort is exactly what a shutdown looks like from inside the walk.
    service._stop.set()
    service.scan(root["id"])
    service._stop.clear()

    assert service.store.total() == before


def test_a_root_that_is_not_reachable_is_recorded_not_raised(service, tmp_path):
    folder = tmp_path / "gone"
    folder.mkdir()
    root = service.add_root(str(folder))
    folder.rmdir()

    service.scan(root["id"])
    assert service.store.root(root["id"])["error"]


# ---------------------------------------------------------------------------
# single-file updates, which is what the watcher drives
# ---------------------------------------------------------------------------
def test_indexing_one_file_adds_it_without_a_full_scan(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])

    fresh = write_png(library / "new.png", {"parameters": infotext("a black cat")})
    service.index_file(fresh)

    total, _items = service.store.search(q="black cat")
    assert total == 1
    assert service.store.total() == 5


def test_a_sidecar_change_reindexes_its_image(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    assert service.store.search(q="mountains")[0] == 0

    (library / "a.png").with_suffix(".txt").write_text("mountains, dawn")
    service.index_file(library / "a.txt")

    total, items = service.store.search(q="mountains")
    assert total == 1
    assert service.store.get(items[0]["id"])["tags"] == "mountains, dawn"


def test_indexing_a_file_that_is_gone_drops_its_row(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    (library / "a.png").unlink()

    service.index_file(library / "a.png")
    assert service.store.total() == 3


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def test_search_filters_sorts_and_pages(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])

    assert service.store.search(q="fox")[0] == 1
    assert service.store.search(q="frog")[0] == 1
    assert service.store.search(source="comfyui")[0] == 1
    assert service.store.search(source="a1111")[0] == 2
    assert service.store.search(model="otherMix")[0] == 1
    assert service.store.search(root=root["id"])[0] == 4
    assert service.store.search(root=root["id"] + 99)[0] == 0

    # "name" sorts on the relative path, so a subfolder groups after the top
    # level rather than interleaving with it.
    _total, by_name = service.store.search(sort="name")
    assert [item["relpath"] for item in by_name] == [
        "a.png",
        "c.png",
        "plain.png",
        "sub/b.png",
    ]
    _total, oldest = service.store.search(sort="oldest")
    _total, newest = service.store.search(sort="newest")
    assert [i["id"] for i in oldest] == list(reversed([i["id"] for i in newest]))

    total, page = service.store.search(sort="name", offset=1, limit=2)
    assert total == 4
    assert [item["name"] for item in page] == ["c.png", "plain.png"]


@pytest.mark.parametrize("query", ['"(*', "NEAR(", "a AND", "***", "  ", "fox OR"])
def test_a_hostile_search_string_never_raises(service, library, query):
    root = service.add_root(str(library))
    service.scan(root["id"])
    total, items = service.store.search(q=query)
    assert total >= 0
    assert isinstance(items, list)


def test_fts_query_quotes_every_term_as_a_prefix():
    assert fts_query("red fox") == '"red"* AND "fox"*'
    assert fts_query('"(*') == ""
    assert fts_query("") == ""


def test_search_is_capped_however_large_a_limit_is_asked_for(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    _total, items = service.store.search(limit=100000)
    assert len(items) <= 500


def test_facets_count_sources_and_models(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])

    facets = service.store.facets()
    sources = {row["value"]: row["count"] for row in facets["sources"]}
    assert sources["a1111"] == 2
    assert sources["comfyui"] == 1
    assert sources["none"] == 1
    models = {row["value"] for row in facets["models"]}
    assert {"lunarMix_v3", "otherMix"} <= models


# ---------------------------------------------------------------------------
# roots
# ---------------------------------------------------------------------------
def test_a_root_must_be_an_existing_folder(service, tmp_path):
    with pytest.raises(ValueError):
        service.add_root(str(tmp_path / "nope"))
    with pytest.raises(ValueError):
        service.add_root(str(write_png(tmp_path / "file.png")))


def test_duplicate_and_nested_roots_are_refused(service, tmp_path):
    outer = tmp_path / "outer"
    (outer / "inner").mkdir(parents=True)
    service.add_root(str(outer))

    with pytest.raises(ValueError):
        service.add_root(str(outer))
    with pytest.raises(ValueError, match="already covered"):
        service.add_root(str(outer / "inner"))
    with pytest.raises(ValueError, match="contains"):
        service.add_root(str(tmp_path))


def test_deleting_a_root_removes_its_rows_and_thumbs(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    _total, items = service.store.search()
    made = [service.thumb(service.store.get(item["id"])) for item in items]
    assert all(path is not None and path.is_file() for path in made)

    assert service.delete_root(root["id"]) is True
    assert service.store.total() == 0
    assert service.store.roots() == []
    assert not any(path.is_file() for path in made)
    assert service.delete_root(root["id"]) is False


def test_a_root_outside_the_project_is_allowed(service, library):
    """The browser reads the user's own folders, wherever they keep them."""
    root = service.add_root(str(library))
    assert root["path"] == str(library.resolve())


# ---------------------------------------------------------------------------
# thumbnails
# ---------------------------------------------------------------------------
def test_a_thumbnail_is_a_256px_webp(service, tmp_path):
    root_dir = tmp_path / "big"
    write_png(root_dir / "wide.png", size=(700, 300))
    root = service.add_root(str(root_dir))
    service.scan(root["id"])
    row = service.store.get(service.store.search()[1][0]["id"])

    path = service.thumb(row)
    assert path is not None and path.suffix == ".webp"
    with Image.open(path) as img:
        assert img.format == "WEBP"
        assert max(img.size) == thumbs.SIZE
        assert img.size == (256, 110)

    # Asking again reuses the file rather than re-encoding it.
    assert service.thumb(row) == path


def test_a_thumbnail_for_a_missing_file_is_not_invented(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    row = service.store.get(service.store.search()[1][0]["id"])
    (library / row["relpath"]).unlink()
    assert service.thumb(row) is None


# ---------------------------------------------------------------------------
# path safety
# ---------------------------------------------------------------------------
def test_a_relpath_that_escapes_its_root_is_refused(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    row = dict(
        service.store.get(service.store.search()[1][0]["id"])
    )
    row["relpath"] = "../outside.png"
    assert service.resolve(row) is None


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------
@pytest.fixture
def client(service, library):
    """A minimal app: the API router plus the service, no worker, no static."""
    app = FastAPI()
    app.include_router(api.router)
    app.state.browser = service
    root = service.add_root(str(library))
    service.scan(root["id"])
    with TestClient(app) as test_client:
        test_client.root_id = root["id"]
        yield test_client


def test_routes_list_roots_and_status(client, service):
    roots = client.get("/api/browser/roots").json()["roots"]
    assert len(roots) == 1
    assert roots[0]["count"] == 4
    assert roots[0]["state"] == "idle"
    assert roots[0]["enabled"] is True

    status = client.get("/api/browser/status").json()
    assert status["total"] == 4
    assert status["scanning"] is False
    assert status["queued"] == 0
    assert len(status["roots"]) == 1


def test_routes_search_and_facets(client):
    body = client.get("/api/browser/search", params={"q": "fox"}).json()
    assert body["total"] == 1
    item = body["items"][0]
    assert set(item) == {
        "id",
        "name",
        "relpath",
        "root_id",
        "width",
        "height",
        "mtime",
        "source",
        "model",
    }

    assert client.get("/api/browser/search", params={"q": '"(*'}).status_code == 200

    facets = client.get("/api/browser/facets").json()
    assert {"sources", "models"} == set(facets)


def test_route_image_detail_has_the_whole_contract(client):
    image_id = client.get(
        "/api/browser/search", params={"q": "fox"}
    ).json()["items"][0]["id"]
    body = client.get(f"/api/browser/image/{image_id}").json()

    assert set(body) == {
        "id",
        "path",
        "name",
        "root_id",
        "width",
        "height",
        "size",
        "mtime",
        "format",
        "source",
        "prompt",
        "negative",
        "model",
        "sampler",
        "scheduler",
        "steps",
        "cfg",
        "seed",
        "params",
        "infotext",
        "tags",
        "raw",
    }
    assert body["name"] == "a.png"
    assert body["source"] == "a1111"
    assert body["params"]["prompt"] == "a red fox"
    assert body["params"]["negative_prompt"] == "blurry"
    assert "parameters" in body["raw"]

    assert client.get("/api/browser/image/999999").status_code == 404


def test_route_thumb_and_file(client, library):
    image_id = client.get(
        "/api/browser/search", params={"q": "fox"}
    ).json()["items"][0]["id"]

    thumb = client.get(f"/api/browser/thumb/{image_id}")
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/webp"
    assert "no-cache" in thumb.headers["cache-control"]

    original = client.get(f"/api/browser/file/{image_id}")
    assert original.status_code == 200
    assert original.content == (library / "a.png").read_bytes()


def test_a_missing_file_404s_and_drops_the_row(client, service, library):
    image_id = client.get(
        "/api/browser/search", params={"q": "fox"}
    ).json()["items"][0]["id"]
    (library / "a.png").unlink()

    assert client.get(f"/api/browser/file/{image_id}").status_code == 404
    assert service.store.get(image_id) is None
    assert client.get(f"/api/browser/thumb/{image_id}").status_code == 404


def test_routes_add_rescan_and_delete_roots(client, service, tmp_path):
    folder = tmp_path / "second"
    write_png(folder / "x.png", {"parameters": infotext("a lone pine")})

    added = client.post("/api/browser/roots", json={"path": str(folder)})
    assert added.status_code == 200
    body = added.json()
    assert body["ok"] is True
    assert body["root"]["path"] == str(folder.resolve())

    assert client.post("/api/browser/roots", json={"path": str(folder)}).status_code == 400
    assert client.post("/api/browser/roots", json={"path": ""}).status_code == 400
    missing = client.post("/api/browser/roots", json={"path": str(tmp_path / "nope")})
    assert missing.status_code == 400
    assert "detail" in missing.json()

    assert client.post("/api/browser/rescan", json={"root_id": None}).json() == {"ok": True}
    assert client.post(
        "/api/browser/rescan", json={"root_id": body["root"]["id"]}
    ).json() == {"ok": True}

    assert client.delete(f"/api/browser/roots/{body['root']['id']}").json() == {"ok": True}
    assert client.delete("/api/browser/roots/999999").status_code == 404


def test_the_routes_503_when_the_browser_is_not_running():
    app = FastAPI()
    app.include_router(api.router)
    app.state.browser = None
    with TestClient(app) as bare:
        assert bare.get("/api/browser/status").status_code == 503
        assert bare.get("/api/browser/roots").status_code == 503


# ---------------------------------------------------------------------------
# searching inside words and by file name; the tag list
# ---------------------------------------------------------------------------
def test_a_search_matches_part_of_a_word(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])

    # "hal" is the middle of "whale": a prefix index would never find it.
    total, items = service.store.search(q="hal")
    assert total == 1
    assert items[0]["name"] == "b.png"
    assert service.store.search(q="ro")[0] == 1  # "frog"
    assert service.store.search(q="red whale")[0] == 0  # every word must match


def test_a_search_matches_the_file_name_and_its_folder(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])

    assert {item["name"] for item in service.store.search(q="plain")[1]} == {"plain.png"}
    assert {item["name"] for item in service.store.search(q="sub")[1]} == {"b.png"}


def test_an_underscore_in_a_search_is_not_a_wildcard(service, tmp_path):
    root_dir = tmp_path / "under"
    write_png(root_dir / "a_b.png")
    write_png(root_dir / "axb.png")
    root = service.add_root(str(root_dir))
    service.scan(root["id"])

    assert {item["name"] for item in service.store.search(q="a_b")[1]} == {"a_b.png"}


def test_the_tag_list_counts_tags_across_pictures(service, tmp_path):
    from lunar.browser.store import split_tags

    assert split_tags("(red hair:1.2), Blue Eyes,\n<lora:x:0.8>, [smile]") == [
        "red hair",
        "blue eyes",
        "smile",
    ]

    root_dir = tmp_path / "tagged"
    write_png(root_dir / "one.png", {"parameters": infotext("fox, forest, (snow:1.3)")})
    write_png(root_dir / "two.png", {"parameters": infotext("fox, river")})
    write_png(root_dir / "bare.png")
    root = service.add_root(str(root_dir))
    service.scan(root["id"])

    tags = service.store.tags()
    assert tags[0] == {"value": "fox", "count": 2}
    assert {tag["value"] for tag in tags} == {"fox", "forest", "snow", "river"}
    assert service.store.tags(root=root["id"] + 99) == []
    assert len(service.store.tags(limit=2)) == 2


def test_prune_missing_drops_rows_and_thumbs_of_vanished_files(service, library):
    root = service.add_root(str(library))
    service.scan(root["id"])
    _total, items = service.store.search(q="whale")
    row = service.store.get(items[0]["id"])
    thumb = service.thumb(row)
    assert thumb is not None and thumb.is_file()

    (library / "sub" / "b.png").unlink()
    # no scan, no watcher: only the prune knows the file is gone
    assert service.prune_missing() == 1

    assert service.store.get(row["id"]) is None
    assert not thumb.is_file()
    assert service.store.total() == 3


def test_prune_missing_leaves_an_unreachable_root_alone(service, library, tmp_path):
    root = service.add_root(str(library))
    service.scan(root["id"])
    moved = tmp_path / "away"
    library.rename(moved)

    assert service.prune_missing() == 0
    assert service.store.total() == 4


def test_prune_missing_only_looks_at_roots_that_overlap(service, library, tmp_path):
    root = service.add_root(str(library))
    service.scan(root["id"])
    (library / "a.png").unlink()

    assert service.prune_missing(tmp_path / "elsewhere") == 0
    assert service.prune_missing(tmp_path) == 1


def test_route_thumb_of_a_deleted_file_is_404_and_drops_the_row(client, library):
    _total, items = (lambda r: (r["total"], r["items"]))(client.get("/api/browser/search").json())
    image_id = items[0]["id"]
    assert client.get(f"/api/browser/thumb/{image_id}").status_code == 200
    (library / items[0]["relpath"]).unlink()

    assert client.get(f"/api/browser/thumb/{image_id}").status_code == 404
    ids = [item["id"] for item in client.get("/api/browser/search").json()["items"]]
    assert image_id not in ids


# ---------------------------------------------------------------------------
# nothing lost, nothing left behind
# ---------------------------------------------------------------------------
def test_the_first_scan_after_a_restart_drops_deleted_files(tmp_path, library):
    db = tmp_path / "db" / "index.db"
    first = BrowserService(BrowserStore(db), tmp_path / "thumbs")
    root = first.add_root(str(library))
    for _ in range(3):
        first.scan(root["id"])
    first.stop(timeout=2.0)
    (library / "a.png").unlink()

    second = BrowserService(BrowserStore(db), tmp_path / "thumbs")
    try:
        second.scan(root["id"])
        assert second.store.total() == 3
    finally:
        second.stop(timeout=2.0)


def test_a_folder_that_cannot_be_listed_keeps_its_images(service, library, monkeypatch):
    from lunar.browser import scanner

    root = service.add_root(str(library))
    service.scan(root["id"])
    (library / "a.png").unlink()
    real = scanner.os.scandir

    def scandir(path):
        if str(path).endswith("sub"):
            raise OSError("the network name is no longer available")
        return real(path)

    monkeypatch.setattr(scanner.os, "scandir", scandir)
    service.scan(root["id"])
    # a.png is really gone; sub/b.png only could not be seen
    assert service.store.total() == 3
    monkeypatch.undo()
    assert service.scan(root["id"])["parsed"] == 0


def test_an_unreachable_root_does_not_drop_the_row(client, service, library):
    image_id = client.get("/api/browser/search", params={"q": "fox"}).json()["items"][0]["id"]
    library.rename(library.with_name("away"))
    assert client.get(f"/api/browser/image/{image_id}").status_code == 503
    service.index_file(library / "a.png")
    assert service.store.get(image_id) is not None


# ---------------------------------------------------------------------------
# save as template
# ---------------------------------------------------------------------------
def test_save_as_template_copies_and_lists_the_folder(client, library, tmp_path, monkeypatch):
    folder = tmp_path / "templates"
    monkeypatch.setattr(api.paths, "TEMPLATES_DIR", folder)
    (library / "a.txt").write_text("fox, red", encoding="utf-8")
    original = (library / "a.png").read_bytes()
    image_id = client.get("/api/browser/search", params={"q": "fox"}).json()["items"][0]["id"]
    url = f"/api/browser/image/{image_id}/template"

    assert client.post(url).json() == {"ok": True, "name": "a.png"}
    assert client.post(url).json() == {"ok": True, "name": "a_1.png"}
    assert (folder / "a.png").read_bytes() == original == (library / "a.png").read_bytes()
    assert (folder / "a_1.txt").read_text(encoding="utf-8") == "fox, red"

    roots = client.get("/api/browser/roots").json()["roots"]
    mine = [root for root in roots if root["path"] == str(folder.resolve())]
    assert len(mine) == 1 and mine[0]["count"] == 2
    copy = client.get("/api/browser/search", params={"root": mine[0]["id"]}).json()["items"][0]
    again = client.post(f"/api/browser/image/{copy['id']}/template")
    assert again.status_code == 400
