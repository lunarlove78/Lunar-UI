"""Real CSV editing, confined to temporary tag folders and a standalone API."""

import csv

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.server import api, tags


@pytest.fixture
def editor(tmp_path, monkeypatch):
    folder = tmp_path / "tags"
    folder.mkdir()
    monkeypatch.setattr(paths, "TAGS_DIR", folder)
    monkeypatch.setattr(tags, "tags_dirs", lambda: [folder])
    path = folder / "sample.csv"
    path.write_text('name,category,count,aliases\n'
                    'zebra,0,3,"stripe,Black White"\n'
                    'blue_eyes,4,100,"azure_eyes,be"\n'
                    'artist,1,2,"paint"\n', encoding="utf-8")
    (folder / "other.csv").write_text("outside,0,1,\n", encoding="utf-8")
    (folder / "not.json").write_text("{}", encoding="utf-8")
    tags.reset_cache()
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        yield client, path, app
    tags.reset_cache()


def rows(client, **params):
    response = client.get("/api/tags/file/rows", params={"file": "sample.csv", **params})
    assert response.status_code == 200, response.text
    return response.json()


def save(client, stamp, **changes):
    return client.post("/api/tags/file/save", json={
        "file": "sample.csv", "expect": {"mtime": stamp["mtime"], "size": stamp["size"]},
        "changes": {"edit": [], "add": [], "delete": [], **changes},
    })


def test_rows_page_in_file_order_and_alias_contains(editor):
    client, _, _ = editor
    page = rows(client, offset=1, limit=1)
    assert (page["total"], page["matched"], page["offset"]) == (3, 3, 1)
    assert page["rows"] == [{"id": 1, "name": "blue_eyes", "category": 4, "count": 100,
                             "aliases": ["azure_eyes", "be"]}]
    assert rows(client, q="URE EYE")["rows"][0]["id"] == 1
    assert rows(client, q="BLACK_WHITE")["rows"][0]["id"] == 0
    assert rows(client, q="EBR")["rows"][0]["name"] == "zebra"
    assert rows(client, offset=20)["rows"] == []
    assert rows(client, q="absent")["matched"] == 0


def test_save_roundtrip_quotes_header_order_and_backup_once(editor):
    client, path, _ = editor
    original = path.read_bytes()
    page = rows(client)
    edit = {**page["rows"][0], "name": 'striped, "zebra"', "aliases": ["one", 'two "quoted"']}
    added = {"name": "new_tag", "category": 5, "count": 12, "aliases": ["first", "second"]}
    response = save(client, page, edit=[edit], add=[added], delete=[1])
    assert response.status_code == 200, response.text
    assert response.json()["total"] == 3
    assert path.with_name("sample.csv.bak").read_bytes() == original
    with path.open(encoding="utf-8", newline="") as handle:
        records = list(csv.reader(handle))
    assert records[0] == ["name", "category", "count", "aliases"]
    assert records[1] == [edit["name"], "0", "3", 'one,two "quoted"']
    assert records[2][0] == "artist"
    assert records[3] == ["new_tag", "5", "12", "first,second"]
    current = rows(client)
    assert current["rows"][0]["aliases"] == edit["aliases"]
    assert save(client, current, delete=[2]).status_code == 200
    assert path.with_name("sample.csv.bak").read_bytes() == original
    assert not list(path.parent.glob("tmp*"))


def test_save_without_header_and_autocomplete_reloads(editor):
    client, path, _ = editor
    path.write_text("old,0,1,\n", encoding="utf-8")
    old = tags.table_for(path)
    page = rows(client)
    assert save(client, page, edit=[{**page["rows"][0], "name": "fresh"}]).status_code == 200
    assert tags.table_for(path) is not old
    assert tags.table_for(path).names == ["fresh"]
    assert path.read_text(encoding="utf-8") == "fresh,0,1,\n"


def test_preserves_comments_untouched_columns_and_existing_backup(editor):
    client, path, _ = editor
    path.write_text('# export comment\nname,category,count,aliases\n'
                    'quality,5,Quality description,,extra\n'
                    'ordinary,0,2,\n', encoding="utf-8")
    backup = path.with_name("sample.csv.bak")
    backup.write_bytes(b"original backup")
    page = rows(client)
    response = save(client, page, add=[{"name": "#literal", "category": 0, "count": 0, "aliases": []}])
    assert response.status_code == 200
    with path.open(encoding="utf-8", newline="") as handle:
        records = list(csv.reader(handle))
    assert records[:3] == [["# export comment"], ["name", "category", "count", "aliases"],
                           ["quality", "5", "Quality description", "", "extra"]]
    assert rows(client)["rows"][-1]["name"] == "#literal"
    assert backup.read_bytes() == b"original backup"


def test_stale_stamp_returns_409_without_backup_or_write(editor):
    client, path, _ = editor
    page = rows(client)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("external,0,1,\n")
    current = path.read_bytes()
    response = save(client, page, delete=[0])
    assert response.status_code == 409
    assert path.read_bytes() == current
    assert not path.with_name("sample.csv.bak").exists()


def test_check_exact_kinds_skip_and_file_scope(editor):
    client, _, _ = editor
    def check(text, **params):
        response = client.get("/api/tags/file/check", params={"file": "sample.csv", "text": text, **params})
        assert response.status_code == 200
        return response.json()["conflicts"]
    assert check("BLUE EYES") == [{"kind": "tag", "name": "blue_eyes", "detail": ""}]
    assert check("AZURE EYES") == [{"kind": "alias", "name": "azure_eyes", "detail": "blue_eyes"}]
    assert check("BLUE EYES", skip_id=1) == []
    assert check("azure eyes", skip_id=1) == []
    for text in ("", "blue", "outside"):
        assert check(text) == []


def test_cache_reused_and_refreshes_on_external_write(editor, monkeypatch):
    client, path, _ = editor
    rows(client)
    with monkeypatch.context() as patch:
        patch.setattr(tags.csv, "reader", lambda *_: pytest.fail("reparsed unchanged CSV"))
        assert rows(client, q="stripe")["matched"] == 1
        assert client.get("/api/tags/file/check", params={"file": "sample.csv", "text": "stripe"}).json()["conflicts"]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("fresh,3,1,\n")
    assert rows(client, q="fresh")["matched"] == 1


@pytest.mark.parametrize("filename", ["../sample.csv", "tags/sample.csv", "tags\\sample.csv", "C:sample.csv", "not.json", "missing.csv", "", "sample.csv\x00"])
def test_reject_paths_and_non_csv_on_every_route(editor, filename):
    client, _, _ = editor
    for route in ("rows", "check"):
        response = client.get(f"/api/tags/file/{route}", params={"file": filename})
        assert response.status_code == 400
        assert "detail" in response.json()
    assert client.post("/api/tags/file/save", json={"file": filename}).status_code == 400


@pytest.mark.parametrize("field,value", [("name", " "), ("name", None), ("category", 100), ("category", -1), ("category", True),
                                       ("count", -1), ("count", 1.5), ("count", "2"),
                                       ("aliases", "alias"), ("aliases", [1])])
def test_invalid_rows_do_not_write_or_create_backup(editor, field, value):
    client, path, _ = editor
    page = rows(client)
    original = path.read_bytes()
    added = {"name": "valid", "category": 0, "count": 1, "aliases": [], field: value}
    assert save(client, page, add=[added]).status_code == 400
    assert path.read_bytes() == original
    assert not path.with_name("sample.csv.bak").exists()


@pytest.mark.parametrize("params", [{"offset": -1}, {"limit": 0}, {"limit": 101}, {"offset": "bad"}])
def test_invalid_paging_returns_400(editor, params):
    client, _, _ = editor
    assert client.get("/api/tags/file/rows", params={"file": "sample.csv", **params}).status_code == 400


@pytest.mark.parametrize("changes", [{"delete": [10]}, {"delete": [True]}, {"add": {}},
                                    {"edit": [{"id": -1, "name": "a", "category": 0, "count": 0, "aliases": []}]}])
def test_invalid_changes_return_400(editor, changes):
    client, _, _ = editor
    assert save(client, rows(client), **changes).status_code == 400


def test_local_only_and_malformed_body(editor):
    client, _, app = editor
    with TestClient(app, client=("192.0.2.1", 50000)) as remote:
        for route in ("rows", "check"):
            assert remote.get(f"/api/tags/file/{route}", params={"file": "sample.csv"}).status_code == 403
        assert remote.post("/api/tags/file/save", json={}).status_code == 403
    for body in (None, [], {}, {"file": "sample.csv", "changes": {}, "expect": {}}):
        assert client.post("/api/tags/file/save", json=body).status_code == 400
    assert client.post("/api/tags/file/save", content="{").status_code == 400
