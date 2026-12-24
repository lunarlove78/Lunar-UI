"""Autocomplete editor contracts, using only temporary tables and user files."""

from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lunar.server import api, tags


@pytest.fixture
def editor(tmp_path, monkeypatch):
    folder = tmp_path / "tags"
    folder.mkdir()
    (folder / "main.csv").write_text(
        'blue_eyes,4,100,"azure_eyes,be"\n'
        'blue_hair,0,90,"azure_hair"\n'
        'blue_sky,0,80,\n'
        'other,0,1,"blue eyes"\n'
        'Spaced Tag,1,2,"spaced alias"\n'
        'Straße,0,1,\n', encoding="utf-8",
    )
    (folder / "extra.csv").write_text('best_quality,5,0,"bq"\n', encoding="utf-8")
    (folder / "dict.csv").write_text('blueberry,0,1,"berry"\n', encoding="utf-8")
    monkeypatch.setattr(tags, "tags_dirs", lambda: [folder])
    monkeypatch.setattr(tags, "user_file", lambda: tmp_path / "my-tags.txt")
    monkeypatch.setattr(tags, "usage_file", lambda: tmp_path / "usage.json")
    monkeypatch.setattr(tags, "config", lambda: tags.Config(
        tag_file="main.csv", extra_file="extra.csv", dictionary_file="dict.csv",
        frequency_sort=False,
    ))
    tags.reset_cache()
    tags.write_user_text("my_tag, Character, my_alias\nmq => masterpiece, best quality\n-blue_hair\n")
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as client:
        yield client, folder
    tags.reset_cache()


def test_hidden_lines_parse_alongside_existing_kinds():
    rows, errors = tags.parse_user_text("# keep\nplain\n - Blue Eyes \nmq => best quality\n")
    assert errors == []
    assert [(row.name, row.hidden) for row in rows] == [
        ("plain", False), ("Blue Eyes", True), ("mq", False),
    ]
    assert rows[1].aliases == []
    assert rows[1].replacement is None


def test_invalid_hidden_lines_report_their_line():
    rows, errors = tags.parse_user_text("-\n-x,y\n-x => y\nvalid\n")
    assert [row.name for row in rows] == ["valid"]
    assert [error["line"] for error in errors] == [1, 2, 3]


def test_hidden_names_and_their_aliases_are_excluded_and_results_refill(editor):
    tags.write_user_text("-BLUE EYES\n-blue_hair\n")
    assert [item["name"] for item in tags.search("blue", 1)] == ["blue_sky"]
    assert tags.search("azure", 5) == []
    assert tags.search("-b", 5) == []


def test_hidden_applies_to_user_chant_extra_and_dictionary_sources(editor, monkeypatch):
    tags.write_user_text("blue_user, , blue_alias\n-blue_user\n-blue_chant\n-best_quality\n-blueberry\n")
    monkeypatch.setattr(tags, "chants", lambda: [tags.Chant(name="blue_chant", content="blue sky")])
    names = [item["name"] for item in tags.search("blue", 50)]
    assert names == ["blue_eyes", "blue_hair", "blue_sky", "other"]
    assert tags.search("blue_alias", 50) == []
    assert tags.search("bq", 50) == []
    assert tags.search("berry", 50) == []


def test_removing_hidden_line_restores_name_and_alias(editor):
    assert tags.search("azure_hair", 5) == []
    tags.write_user_text("")
    assert tags.search("azure_hair", 5)[0]["name"] == "blue_hair"
    assert tags.search("blue_hair", 5)[0]["name"] == "blue_hair"


def test_bulk_removal_distinguishes_hidden_rows_from_user_tags(editor):
    tags.write_user_text("blue_hair\n-blue_hair\n")
    assert tags.remove_user_tags(["blue hair"]) == 1
    assert tags.read_user_text() == "-blue_hair\n"
    assert tags.remove_user_tags(["-BLUE HAIR"]) == 1
    assert tags.read_user_text() == ""


@pytest.mark.parametrize("text,kind,detail", [
    ("BLUE EYES", "tag", ""),
    ("AZURE EYES", "alias", "blue_eyes"),
    ("MY TAG", "user_tag", ""),
    ("MY ALIAS", "user_alias", "my_tag"),
    ("MQ", "conversion", "masterpiece, best quality"),
    ("BLUE HAIR", "hidden", ""),
    ("SPACED_TAG", "tag", ""),
    ("SPACED_ALIAS", "alias", "Spaced Tag"),
    ("STRASSE", "tag", ""),
    ("BEST QUALITY", "tag", ""),
])
def test_check_route_kinds_and_normalization(editor, text, kind, detail):
    client, _ = editor
    response = client.get("/api/tags/check", params={"text": f" {text} "})
    assert response.status_code == 200
    conflicts = response.json()["conflicts"]
    assert any(item["kind"] == kind and item["detail"] == detail for item in conflicts)
    assert all(set(item) == {"kind", "name", "detail"} for item in conflicts)


def test_check_returns_all_collisions_instead_of_only_the_first(editor):
    tags.write_user_text("blue_eyes, , blue eyes\nblue eyes => target\n-blue_eyes\n")
    conflicts = tags.check("BLUE EYES")
    assert {item["kind"] for item in conflicts} == {
        "tag", "alias", "user_tag", "user_alias", "conversion", "hidden",
    }


@pytest.mark.parametrize("text", ["", " ", "blue_ey", "unknown"])
def test_check_is_exact_and_empty_queries_have_no_conflicts(editor, text):
    client, _ = editor
    assert client.get("/api/tags/check", params={"text": text}).json() == {"conflicts": []}


def test_lookup_route_shape_alias_matches_and_hidden_rows(editor):
    client, _ = editor
    response = client.get("/api/tags/lookup", params={"q": "AZURE"})
    assert response.status_code == 200
    assert response.json() == {"items": [
        {"name": "blue_eyes", "category": 4, "aliases": ["azure_eyes", "be"]},
        {"name": "blue_hair", "category": 0, "aliases": ["azure_hair"]},
    ]}
    assert client.get("/api/tags/lookup", params={"q": "SPACED_T"}).json()["items"][0]["name"] == "Spaced Tag"
    assert client.get("/api/tags/lookup", params={"q": "bq"}).json()["items"][0]["category"] == 5


def test_lookup_limits_and_excludes_other_sources(editor):
    client, _ = editor
    assert len(client.get("/api/tags/lookup", params={"q": "blue", "limit": 1}).json()["items"]) == 1
    for query in ("", "my_tag", "mq", "blueberry", "not_here"):
        assert client.get("/api/tags/lookup", params={"q": query}).json() == {"items": []}


def test_editor_ignores_completion_enabled_and_min_chars(editor, monkeypatch):
    settings = replace(tags.config(), enabled=False, min_chars=30)
    monkeypatch.setattr(tags, "config", lambda: settings)
    assert tags.search("blue_eyes") == []
    assert tags.check("blue_eyes")[0]["kind"] == "tag"
    assert tags.lookup("blue")


def test_editor_reuses_cached_tables_and_indexes(editor, monkeypatch):
    tags.lookup("blue")
    tags.check("my_tag")
    _, folder = editor
    table = tags.table_for(folder / "main.csv")
    index = table.editor
    monkeypatch.setattr(tags, "parse_csv", lambda path: pytest.fail("read cached CSV again"))
    assert tags.lookup("azure")
    assert tags.check("azure_eyes")
    assert table.editor is index


def test_editor_indexes_refresh_after_a_table_changes(editor):
    _, folder = editor
    assert tags.lookup("fresh") == []
    with (folder / "main.csv").open("a", encoding="utf-8") as handle:
        handle.write('fresh_tag,3,1,"fresh_alias"\n')
    assert tags.lookup("fresh") == [{"name": "fresh_tag", "category": 3, "aliases": ["fresh_alias"]}]
    assert tags.check("FRESH ALIAS")[0]["detail"] == "fresh_tag"
