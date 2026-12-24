"""The Tagger's dataset view: listing, one file, and the bulk edit.

Everything here runs in the server process against a temp folder, so no worker
and no model is involved.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from lunar.server import api
from lunar.tagger import dataset
from lunar.tagger.dataset import BulkEdit, ReplacePair, edit_tags
from lunar.tagger.files import TaggerPathError


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def tmp_path(tmp_path):
    """The numbered folder the pictures go in. Calls name its parent."""
    folder = tmp_path / "set" / "1_x"
    folder.mkdir(parents=True)
    return folder


def picture(folder, name: str, text: str | None = None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    Image.new("RGB", (32, 24), (120, 90, 40)).save(path)
    if text is not None:
        path.with_suffix(".txt").write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# edit_tags
# ---------------------------------------------------------------------------
def test_remove_matches_whole_tags_only_by_default():
    tags = ["1girl", "girl", "Solo"]
    assert edit_tags(tags, BulkEdit(remove=["girl", "solo"])) == ["1girl"]


def test_remove_inside_matches_substrings():
    assert edit_tags(["1girl", "boy"], BulkEdit(remove=["girl"], inside=True)) == ["boy"]


def test_case_sensitive_remove():
    edit = BulkEdit(remove=["solo"], case_sensitive=True)
    assert edit_tags(["Solo", "solo"], edit) == ["Solo"]


def test_replace_whole_tag_and_inside():
    pair = [ReplacePair(find="hat", replace="cap")]
    assert edit_tags(["hat", "red hat"], BulkEdit(replace=pair)) == ["cap", "red hat"]
    assert edit_tags(["hat", "red hat"], BulkEdit(replace=pair, inside=True)) == [
        "cap",
        "red cap",
    ]


def test_replace_with_nothing_drops_the_tag():
    edit = BulkEdit(replace=[ReplacePair(find="hat", replace="")])
    assert edit_tags(["hat", "boy"], edit) == ["boy"]


def test_replacement_text_is_literal():
    edit = BulkEdit(replace=[ReplacePair(find="a", replace="\\1")], inside=True)
    assert edit_tags(["a"], edit) == ["\\1"]


def test_dedupe_keeps_the_first_spelling_and_place():
    tags = ["Long_Hair", "solo", " long hair", "SOLO", "long  hair"]
    assert edit_tags(tags, BulkEdit(dedupe=True)) == ["Long_Hair", "solo", "long  hair"]


def test_dedupe_alone_is_an_edit():
    assert not BulkEdit(dedupe=True).is_empty()
    assert BulkEdit().is_empty()


def test_dedupe_runs_after_append():
    edit = BulkEdit(append=["extra"], dedupe=True)
    assert edit_tags(["a", "A"], edit) == ["a", "extra"]


def test_prepend_moves_an_existing_tag_to_the_front():
    assert edit_tags(["a", "trigger", "b"], BulkEdit(prepend=["Trigger"])) == [
        "Trigger",
        "a",
        "b",
    ]


def test_append_adds_once_at_the_end():
    assert edit_tags(["x", "a"], BulkEdit(append=["x", "y"])) == ["a", "x", "y"]


def test_empty_edit_is_reported_as_empty():
    assert BulkEdit().is_empty()
    assert BulkEdit(remove=["  "], replace=[ReplacePair(find=" ")]).is_empty()
    assert not BulkEdit(append=["a"]).is_empty()


# ---------------------------------------------------------------------------
# listing and paths
# ---------------------------------------------------------------------------
def test_listing_reports_text_or_none(tmp_path):
    picture(tmp_path, "a.png", "one, two")
    picture(tmp_path, "b.png")
    picture(tmp_path.parent / "2_y", "c.png", "other")
    picture(tmp_path / "deep", "d.png", "nested")
    picture(tmp_path.parent, "loose.png", "loose")

    flat = dataset.listing(str(tmp_path.parent))
    assert [item["rel"] for item in flat["items"]] == ["1_x/a.png", "1_x/b.png", "2_y/c.png"]
    assert flat["items"][0]["text"] == "one, two"
    assert flat["items"][1]["text"] is None
    assert flat["with_txt"] == 2
    assert flat["items"][0]["mtime"] == (tmp_path / "a.png").stat().st_mtime


def test_resolve_refuses_anything_outside_or_not_an_image(tmp_path):
    picture(tmp_path, "a.png", "x")
    picture(tmp_path.parent, "loose.png")
    picture(tmp_path.parent.parent, "outside.png")
    resolved = tmp_path.parent.resolve()
    assert dataset.resolve(resolved, "1_x/a.png").name == "a.png"
    for bad in ("../outside.png", "loose.png", "1_x/a.txt", "1_x/missing.png", ""):
        with pytest.raises(TaggerPathError):
            dataset.resolve(resolved, bad)


def test_save_text_writes_beside_the_image(tmp_path):
    picture(tmp_path, "a.png")
    dataset.save_text(str(tmp_path.parent), "1_x/a.png", "new, tags")
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "new, tags"


# ---------------------------------------------------------------------------
# bulk edit
# ---------------------------------------------------------------------------
def test_dry_run_writes_nothing(tmp_path):
    picture(tmp_path, "a.png", "hat, boy")
    result = dataset.bulk_edit(str(tmp_path.parent), BulkEdit(remove=["hat"]))
    assert result["changed"] == 1
    assert result["samples"] == [{"rel": "1_x/a.png", "before": "hat, boy", "after": "boy"}]
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hat, boy"


def test_apply_writes_only_changed_files_and_skips_missing(tmp_path):
    picture(tmp_path, "a.png", "hat, boy")
    picture(tmp_path, "b.png", "girl\n")
    picture(tmp_path, "c.png")
    result = dataset.bulk_edit(
        str(tmp_path.parent), BulkEdit(remove=["hat"]), dry_run=False
    )
    assert (result["files"], result["missing"], result["changed"]) == (2, 1, 1)
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "boy"
    # untouched down to its trailing newline, and no file invented for c
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "girl\n"
    assert not (tmp_path / "c.txt").exists()


def test_rels_limit_the_scope(tmp_path):
    picture(tmp_path, "a.png", "hat")
    picture(tmp_path, "b.png", "hat")
    dataset.bulk_edit(
        str(tmp_path.parent), BulkEdit(append=["z"]), rels=["1_x/b.png"], dry_run=False
    )
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hat"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "hat, z"


def test_an_empty_edit_is_refused(tmp_path):
    picture(tmp_path, "a.png", "hat")
    with pytest.raises(TaggerPathError):
        dataset.bulk_edit(str(tmp_path.parent), BulkEdit())


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
def test_routes_round_trip(client, tmp_path, monkeypatch):
    from lunar.server import api

    monkeypatch.setattr(api, "TAGGER_THUMBS_DIR", tmp_path.parent.parent / "thumbs")
    data = tmp_path
    picture(data, "a.png", "hat, boy")

    listed = client.post("/api/tagger/dataset", json={"input_dir": str(data.parent)})
    assert listed.status_code == 200
    [item] = listed.json()["items"]
    assert (item["rel"], item["text"]) == ("1_x/a.png", "hat, boy")

    query = {"dir": str(data.parent), "rel": "1_x/a.png"}
    thumb = client.get("/api/tagger/dataset/thumb", params=query)
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/webp"
    assert client.get("/api/tagger/dataset/file", params=query).status_code == 200
    escaped = client.get(
        "/api/tagger/dataset/file", params={"dir": str(data.parent), "rel": "../x.png"}
    )
    assert escaped.status_code == 404

    saved = client.put(
        "/api/tagger/dataset/text",
        json={"input_dir": str(data.parent), "rel": "1_x/a.png", "text": "cap, boy"},
    )
    assert saved.status_code == 200
    assert (data / "a.txt").read_text(encoding="utf-8") == "cap, boy"

    body = {"input_dir": str(data.parent), "edit": {"prepend": ["zz"]}, "dry_run": False}
    edited = client.post("/api/tagger/dataset/edit", json=body)
    assert edited.json()["changed"] == 1
    assert (data / "a.txt").read_text(encoding="utf-8") == "zz, cap, boy"

    empty = client.post("/api/tagger/dataset/edit", json={"input_dir": str(data.parent)})
    assert empty.status_code == 400
    missing = client.post("/api/tagger/dataset", json={"input_dir": str(data / "nope")})
    assert missing.status_code == 400


def test_all_files_dedupe_counts_before_writing_and_ignores_rels(client, tmp_path):
    picture(tmp_path, "visible.png", "Long_Hair, solo, LONG HAIR")
    picture(tmp_path, "hidden.png", "Hat, hat, SOlo, solo")
    picture(tmp_path.parent / "2_y", "other.png", "Blue_Eyes, blue eyes")
    picture(tmp_path, "missing.png")
    body = {"input_dir": str(tmp_path.parent), "rels": None, "edit": {"dedupe": True}}
    dry = client.post("/api/tagger/dataset/edit", json={**body, "dry_run": True})
    assert dry.status_code == 200, dry.text
    assert (dry.json()["files"], dry.json()["changed"], dry.json()["missing"]) == (3, 3, 1)
    assert (tmp_path / "hidden.txt").read_text(encoding="utf-8") == "Hat, hat, SOlo, solo"
    done = client.post("/api/tagger/dataset/edit", json={**body, "dry_run": False})
    assert done.status_code == 200, done.text
    assert done.json()["changed"] == 3
    assert (tmp_path / "visible.txt").read_text(encoding="utf-8") == "Long_Hair, solo"
    assert (tmp_path / "hidden.txt").read_text(encoding="utf-8") == "Hat, SOlo"
    assert (tmp_path.parent / "2_y/other.txt").read_text(encoding="utf-8") == "Blue_Eyes"
    assert not (tmp_path / "missing.txt").exists()


# ---------------------------------------------------------------------------
# one tag out of the whole folder
# ---------------------------------------------------------------------------
def test_remove_tag_takes_every_spelling_and_undo_restores_the_bytes(client, tmp_path):
    a = picture(tmp_path, "a.png", "1girl, long_hair").with_suffix(".txt")
    a.write_bytes(b"1girl,long_hair , Long Hair\r\n")
    b = picture(tmp_path.parent / "2_y", "b.png", "long hair dye, solo").with_suffix(".txt")
    picture(tmp_path, "c.png")
    body = {"input_dir": str(tmp_path.parent), "tag": "long hair"}

    out = client.post("/api/tagger/dataset/remove-tag", json=body).json()
    assert out["changed"] == 1
    assert a.read_bytes() == b"1girl"
    assert b.read_text(encoding="utf-8") == "long hair dye, solo"
    assert not (tmp_path / "c.txt").exists()

    undo = {"token": out["token"]}
    back = client.post("/api/tagger/dataset/remove-tag/undo", json=undo).json()
    assert (back["restored"], back["skipped"]) == (1, 0)
    assert a.read_bytes() == b"1girl,long_hair , Long Hair\r\n"
    assert client.post("/api/tagger/dataset/remove-tag/undo", json=undo).status_code == 400


def test_undo_leaves_a_file_changed_since(tmp_path):
    a = picture(tmp_path, "a.png", "hat, solo").with_suffix(".txt")
    b = picture(tmp_path, "b.png", "hat").with_suffix(".txt")
    out = dataset.remove_tag(str(tmp_path.parent), "hat")
    a.write_text("mine", encoding="utf-8")
    assert dataset.undo_remove(out["token"]) == {"restored": 1, "skipped": 1}
    assert (a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")) == ("mine", "hat")


def test_remove_tag_that_fails_part_way_changes_nothing(tmp_path, monkeypatch):
    a = picture(tmp_path, "a.png", "hat, solo").with_suffix(".txt")
    picture(tmp_path, "b.png", "hat")
    real = type(a).write_bytes

    def write(self, data):
        if self.name == "b.txt":
            raise PermissionError("locked")
        return real(self, data)

    monkeypatch.setattr(type(a), "write_bytes", write)
    with pytest.raises(TaggerPathError):
        dataset.remove_tag(str(tmp_path.parent), "hat")
    assert a.read_text(encoding="utf-8") == "hat, solo"


def test_remove_tag_needs_a_tag(tmp_path):
    picture(tmp_path, "a.png", "hat")
    with pytest.raises(TaggerPathError):
        dataset.remove_tag(str(tmp_path.parent), " ")
