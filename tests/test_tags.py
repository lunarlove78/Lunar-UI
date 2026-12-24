"""Tag autocomplete: the tables, the ranking, and the six routes.

Every test points ``models/tags`` and ``config`` at a tmp folder, so nothing
here reads the real dumps or writes the real ``config/my-tags.txt``.
"""

from __future__ import annotations

import json
import random
import statistics
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.core import settings as settings_module
from lunar.server import tags
from lunar.server import api

# --- the sample data -------------------------------------------------------
TAGS_CSV = """\
1girl,0,6008644,"1girls,sole_female"
blue_eyes,0,1762765,"blueeyes"
blue_hair,0,900000,
blue_sky,0,500000,
solo,0,5000954,"female_solo"
mast,0,1099,
no_count,0,,
only_a_name
"""

EXTRA_CSV = """\
masterpiece,5,Quality tag,,
best_quality,5,Quality tag,,
blue_ribbon_extra,5,Quality tag,,
"""

DICT_CSV = """\
blue,0,3400031103,"bluu,blew"
blueberry,0,120,
solo,0,99,
that,0,3400031103,"thast,taht"
"""


@pytest.fixture
def tagdir(tmp_path, monkeypatch):
    """A throwaway models/tags and config, with the caches emptied."""
    folder = tmp_path / "tags"
    folder.mkdir()
    (folder / "tags.csv").write_text(TAGS_CSV, encoding="utf-8")
    (folder / "extra.csv").write_text(EXTRA_CSV, encoding="utf-8")
    (folder / "dict.csv").write_text(DICT_CSV, encoding="utf-8")

    config = tmp_path / "config"
    config.mkdir()

    monkeypatch.setattr(paths, "TAGS_DIR", folder)
    monkeypatch.setattr(paths, "CONFIG_DIR", config)
    tags.reset_cache()
    yield folder
    tags.reset_cache()


@pytest.fixture
def configured(tagdir, tmp_path, monkeypatch):
    """The settings singleton, pointed at the sample files and a tmp user.yaml.

    ``config/user.yaml`` is never touched: this is its own Settings instance.
    """
    replacement = settings_module.Settings(
        defaults_file=paths.DEFAULTS_FILE, user_file=tmp_path / "user.yaml"
    )
    replacement.update(
        {
            "tagcomplete.tag_file": "tags.csv",
            "tagcomplete.extra_file": "extra.csv",
            "tagcomplete.dictionary_file": "dict.csv",
        },
        persist=False,
    )
    monkeypatch.setattr(settings_module, "_settings", replacement)
    return replacement


def names(items):
    return [item["name"] for item in items]


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------
def test_a_csv_parses_into_sorted_parallel_lists(tagdir):
    table = tags.table_for(tagdir / "tags.csv")
    assert table.keys == sorted(table.keys)
    assert len(table) == 8
    row = table.keys.index("blue_eyes")
    assert table.names[row] == "blue_eyes"
    assert table.counts[row] == 1762765


def test_a_missing_count_and_a_missing_alias_column_are_both_fine(tagdir):
    table = tags.table_for(tagdir / "tags.csv")
    assert table.counts[table.keys.index("no_count")] == 0
    # "only_a_name" is one column and still a row
    assert table.counts[table.keys.index("only_a_name")] == 0
    assert table.cats[table.keys.index("only_a_name")] == 0


def test_prose_where_the_count_goes_becomes_a_description(tagdir):
    table = tags.table_for(tagdir / "extra.csv")
    row = table.keys.index("masterpiece")
    assert table.counts[row] == 0
    assert table.descs[row] == "Quality tag"
    assert table.cats[row] == 5


def test_aliases_point_back_at_their_row(tagdir):
    table = tags.table_for(tagdir / "tags.csv")
    assert table.alias_keys == sorted(table.alias_keys)
    position = table.alias_keys.index("sole_female")
    assert table.names[table.alias_rows[position]] == "1girl"


def test_a_file_that_is_not_there_is_not_a_table(tagdir):
    assert tags.table_for(tagdir / "nope.csv") is None


# ---------------------------------------------------------------------------
# searching
# ---------------------------------------------------------------------------
def test_names_rank_by_count_before_any_alias(configured):
    found = tags.search("blue", 5)
    # the extra file comes first by default, then the tag file's own names in
    # count order
    assert names(found)[0] == "blue_ribbon_extra"
    assert names(found)[1:4] == ["blue_eyes", "blue_hair", "blue_sky"]


def test_an_alias_match_is_offered_under_the_name_it_belongs_to(configured):
    found = tags.search("sole", 3)
    assert found[0]["name"] == "1girl"
    assert found[0]["alias"] == "sole_female"


def test_a_row_already_matched_by_name_is_not_repeated_for_its_alias(configured):
    # "blueeyes" is an alias of blue_eyes, which "blue" already matched
    assert names(tags.search("blue", 5)).count("blue_eyes") == 1


def test_the_extra_file_can_be_moved_below_the_tag_file(configured):
    configured.set("tagcomplete.extra_mode", "after", persist=False)
    found = names(tags.search("blue", 5))
    assert found[0] == "blue_eyes"
    assert "blue_ribbon_extra" in found[-2:]


def test_a_query_shorter_than_the_minimum_finds_nothing(configured):
    assert tags.search("b") == []
    configured.set("tagcomplete.min_chars", 1, persist=False)
    assert tags.search("b")


def test_spaces_are_typed_but_underscores_are_matched(configured):
    assert names(tags.search("blue e", 3))[0] == "blue_eyes"


def test_turning_it_off_answers_nothing(configured):
    configured.set("tagcomplete.enabled", False, persist=False)
    assert tags.search("blue") == []


# ---------------------------------------------------------------------------
# the dictionary
# ---------------------------------------------------------------------------
def test_dictionary_words_come_after_every_tag(configured):
    found = tags.search("blue", 6)
    sources = [item["source"] for item in found]
    assert sources.index("dict") == len(sources) - sources.count("dict")
    assert found[-2]["name"] == "blue"
    # a corpus frequency is not an image count, so it is not shown as one
    assert found[-1]["count"] == 0


def test_a_dictionary_word_that_is_already_a_tag_is_dropped(configured):
    found = tags.search("solo", 5)
    assert names(found) == ["solo"]
    assert found[0]["source"] == "tag"


def test_the_dictionary_can_be_turned_off(configured):
    configured.set("tagcomplete.use_dictionary", False, persist=False)
    assert "blueberry" not in names(tags.search("blueb", 5))


# ---------------------------------------------------------------------------
# the user's own file
# ---------------------------------------------------------------------------
def test_user_file_parsing():
    rows, errors = tags.parse_user_text(
        "\n".join(
            [
                "# a comment",
                "",
                "plain_tag",
                "my_char, Character, mc|charry",
                "numbered, 4",
                "mq => masterpiece, best quality, highres",
            ]
        )
    )
    assert errors == []
    assert [row.name for row in rows] == [
        "plain_tag",
        "my_char",
        "numbered",
        "mq",
    ]
    assert rows[1].category == "Character"
    assert rows[1].aliases == ["mc", "charry"]
    assert rows[2].category == 4
    assert rows[3].replacement == "masterpiece, best quality, highres"


def test_user_file_errors_are_reported_per_line():
    rows, errors = tags.parse_user_text(
        "\n".join(
            [
                "good_tag",
                " => nothing before",
                "bad =>",
                ", no name",
                "a, b, c, d",
            ]
        )
    )
    assert [row.name for row in rows] == ["good_tag"]
    assert [error["line"] for error in errors] == [2, 3, 4, 5]
    assert all(error["message"] for error in errors)


def test_the_user_file_outranks_everything_and_carries_its_replacement(configured):
    tags.write_user_text("blue_special\nbq => blue_eyes, best quality\n")
    found = tags.search("blue", 5)
    assert found[0] == {
        "name": "blue_special",
        "category": 0,
        "count": 0,
        "source": "user",
    }
    replacement = tags.search("bq", 5)[0]
    assert replacement["replacement"] == "blue_eyes, best quality"


def test_the_user_file_is_re_read_when_it_changes(configured):
    tags.write_user_text("zz_first\n")
    assert names(tags.search("zz_", 3)) == ["zz_first"]

    path = tags.user_file()
    stamp = path.stat().st_mtime_ns
    path.write_text("zz_second\n", encoding="utf-8")
    if path.stat().st_mtime_ns == stamp:  # a very fast filesystem
        import os

        os.utime(path, ns=(stamp + 1_000_000, stamp + 1_000_000))

    assert names(tags.search("zz_", 3)) == ["zz_second"]


def test_a_csv_is_re_read_when_it_changes(configured, tagdir):
    assert "blue_new" not in names(tags.search("blue_n", 5))
    path = tagdir / "tags.csv"
    path.write_text(TAGS_CSV + "blue_new,0,7,\n", encoding="utf-8")
    assert "blue_new" in names(tags.search("blue_n", 5))


def test_appending_one_line_creates_the_file_and_never_repeats_it(configured):
    assert not tags.user_file().exists()
    tags.append_user_line("appended_tag")
    tags.append_user_line("appended_tag")
    assert tags.read_user_text().splitlines() == ["appended_tag"]
    tags.append_user_line("mq", "masterpiece, highres")
    assert tags.read_user_text().splitlines()[-1] == "mq => masterpiece, highres"


def test_appending_many_lines_dedupes_inside_and_against_the_file(configured):
    assert tags.append_user_lines(["one", "two"]) == 2
    assert tags.append_user_lines(["two", "three", "three", " ", ""]) == 1
    assert tags.read_user_text().splitlines() == ["one", "two", "three"]


def test_appending_many_lines_writes_the_file_once(configured, monkeypatch):
    writes: list[str] = []
    real = tags._write_atomic
    monkeypatch.setattr(
        tags,
        "_write_atomic",
        lambda path, text: (writes.append(text), real(path, text))[1],
    )
    assert tags.append_user_lines(["a", "b", "c"]) == 3
    assert len(writes) == 1


def test_appending_nothing_new_writes_nothing(configured, monkeypatch):
    tags.append_user_lines(["only"])
    monkeypatch.setattr(
        tags, "_write_atomic", lambda path, text: pytest.fail("wrote anyway")
    )
    assert tags.append_user_lines(["only", "", "  "]) == 0
    assert tags.append_user_lines([]) == 0


# ---------------------------------------------------------------------------
# usage counts
# ---------------------------------------------------------------------------
def test_a_used_tag_is_boosted_above_a_bigger_one(configured):
    assert names(tags.search("blue", 4))[1] == "blue_eyes"
    tags.record_use("blue_sky")
    found = names(tags.search("blue", 4))
    assert found[1] == "blue_sky"

    configured.set("tagcomplete.frequency_sort", False, persist=False)
    assert names(tags.search("blue", 4))[1] == "blue_eyes"


def test_usage_is_counted_and_capped(configured, monkeypatch):
    monkeypatch.setattr(tags, "USAGE_CAP", 3)
    assert tags.record_use("a") == 1
    assert tags.record_use("a") == 2
    for name in ("b", "c", "d", "e"):
        tags.record_use(name)
    stored = json.loads(tags.usage_file().read_text(encoding="utf-8"))
    assert len(stored) <= 3
    assert stored["a"] == 2


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------
@pytest.fixture
def client(configured):
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as test_client:
        yield test_client


def test_search_route(client):
    body = client.get("/api/tags/search", params={"q": "blue", "limit": 3}).json()
    assert len(body["items"]) == 3
    assert body["items"][0]["source"] == "extra"


def test_search_route_with_a_short_query(client):
    assert client.get("/api/tags/search", params={"q": "b"}).json() == {"items": []}


def test_files_route_lists_the_folder(client):
    assert client.get("/api/tags/files").json() == {
        "files": ["dict.csv", "extra.csv", "tags.csv"]
    }


def test_used_route_records_one_use(client):
    body = client.post("/api/tags/used", json={"name": "blue_sky"}).json()
    assert body == {"ok": True, "used": 1}
    assert tags.usage()["blue_sky"] == 1


def test_the_user_file_round_trips_through_its_two_routes(client, monkeypatch):
    from lunar.server import api

    monkeypatch.setattr(api, "_is_local", lambda request: True)
    body = client.put("/api/tags/user", json={"text": "mine\nbad =>\n"}).json()
    assert body["errors"] == [{"line": 2, "message": "nothing after =>"}]
    assert client.get("/api/tags/user").json()["text"] == "mine\nbad =>\n"


def test_writing_the_user_file_is_refused_from_another_machine(client):
    # TestClient's client host is "testclient", which is not localhost.
    response = client.put("/api/tags/user", json={"text": "nope\n"})
    assert response.status_code == 403
    assert not tags.user_file().exists()


def test_the_add_route_appends_and_refuses_an_empty_tag(client):
    assert client.post("/api/tags/user/add", json={"tag": "quick"}).json()["ok"]
    assert tags.read_user_text() == "quick\n"
    assert client.post("/api/tags/user/add", json={"tag": " "}).status_code == 400


def test_the_add_many_route_reports_how_many_landed(client):
    body = client.post("/api/tags/user/add-many", json={"tags": ["a", "b", "a", ""]})
    assert body.status_code == 200, body.text
    assert body.json() == {"added": 2}
    assert tags.read_user_text() == "a\nb\n"

    again = client.post("/api/tags/user/add-many", json={"tags": ["b", "c"]})
    assert again.json() == {"added": 1}


def test_the_add_many_route_refuses_anything_but_a_list_of_strings(client):
    for payload in ({"tags": "a"}, {"tags": [1]}, {}, {"tags": ["x"] * 501}):
        assert client.post("/api/tags/user/add-many", json=payload).status_code == 400


# ---------------------------------------------------------------------------
# a file the size of the real one
# ---------------------------------------------------------------------------
def test_three_hundred_thousand_rows_still_answer_in_under_20ms(tagdir, configured):
    """The merged dump is 322k rows. A keystroke cannot wait on a scan."""
    words = [
        f"{a}{b}{c}"
        for a in "abcdefghijklmnopqrstuvwxyz"
        for b in "abcdefghijklmnopqrstuvwxyz"
        for c in "abcdefghijklmnopqrstuvwxyz"
    ]
    rng = random.Random(7)
    big = tagdir / "big.csv"
    with big.open("w", encoding="utf-8", newline="") as handle:
        for index in range(300_000):
            stem = words[index % len(words)]
            handle.write(
                f"{stem}_{index},{index % 6},{rng.randint(1, 5_000_000)},"
                f'"{stem}_alias_{index}"\n'
            )
    try:
        configured.update(
            {
                "tagcomplete.tag_file": "big.csv",
                "tagcomplete.extra_file": "",
                "tagcomplete.use_dictionary": False,
            },
            persist=False,
        )
        assert len(tags.table_for(big)) == 300_000

        samples = []
        for _ in range(200):
            query = rng.choice(words)[:2] if rng.random() < 0.5 else rng.choice(words)
            started = time.perf_counter()
            tags.search(query, 5)
            samples.append((time.perf_counter() - started) * 1000)
        average = statistics.mean(samples)
        assert average < 20.0, f"{average:.2f} ms average"
    finally:
        tags.reset_cache()
        big.unlink()


# ---------------------------------------------------------------------------
# paths.models_root: a second tags folder searched alongside models/tags
# ---------------------------------------------------------------------------
SHARED_CSV = """\
shared_tag,0,4242,
blue_shared,0,4241,
"""


@pytest.fixture
def secondary_tags(tmp_path, configured):
    """A ``<models_root>/tags`` folder, searched after the primary one."""
    root = tmp_path / "second"
    folder = root / "tags"
    folder.mkdir(parents=True)
    (folder / "shared.csv").write_text(SHARED_CSV, encoding="utf-8")
    configured.update({"paths.models_root": str(root)}, persist=False)
    tags.reset_cache()
    yield folder
    configured.update({"paths.models_root": ""}, persist=False)
    tags.reset_cache()


def test_without_a_models_root_only_the_primary_tags_folder_is_searched(
    tagdir, configured
):
    assert tags.tags_dirs() == [tagdir]


def test_the_secondary_tags_folder_is_searched_too(tagdir, secondary_tags):
    assert tags.tags_dirs() == [tagdir, secondary_tags]


def test_a_tag_file_only_in_the_secondary_folder_resolves(
    tagdir, secondary_tags, configured
):
    assert tags._named("shared.csv") == secondary_tags / "shared.csv"
    configured.update(
        {
            "tagcomplete.tag_file": "shared.csv",
            "tagcomplete.extra_file": "",
            "tagcomplete.use_dictionary": False,
        },
        persist=False,
    )
    assert names(tags.search("shared", 5)) == ["shared_tag"]


def test_the_files_listing_merges_both_folders(tagdir, secondary_tags):
    assert tags.files() == ["dict.csv", "extra.csv", "shared.csv", "tags.csv"]


def test_the_primary_folder_wins_a_duplicate_tag_file_name(tagdir, secondary_tags):
    (secondary_tags / "tags.csv").write_text(SHARED_CSV, encoding="utf-8")
    assert tags.files().count("tags.csv") == 1
    assert tags._named("tags.csv") == tagdir / "tags.csv"


def test_a_setting_still_cannot_walk_out_of_a_tags_folder(tagdir, secondary_tags):
    assert tags._named("../shared.csv") is None
    assert tags._named("sub/shared.csv") is None
    assert tags._named("..") is None


def test_writes_stay_out_of_the_secondary_folder(tagdir, secondary_tags):
    before = sorted(entry.name for entry in secondary_tags.iterdir())
    tags.append_user_line("mytag")
    tags.record_use("mytag")
    assert tags.tags_dir() == tagdir
    assert sorted(entry.name for entry in secondary_tags.iterdir()) == before
    assert (paths.CONFIG_DIR / "my-tags.txt").is_file()
    assert (paths.CONFIG_DIR / "tag-usage.json").is_file()


def test_remove_many_matches_parsed_names_and_preserves_other_lines(client):
    tags.write_user_text("# keep this\nLong_Hair, Character, hair\nMq => masterpiece, high quality\nlong hair\nkeep => Long_Hair\nbad =>\n")
    result = client.post("/api/tags/user/remove-many", json={"tags": ["LONG HAIR", "mq => ignored", "mq"]})
    assert result.status_code == 200, result.text
    assert result.json() == {"removed": 3}
    assert tags.read_user_text() == "# keep this\nkeep => Long_Hair\nbad =>\n"
    assert not any(row.name.casefold() == "mq" for row in tags.user_rows())


def test_my_tags_writes_at_once_never_lose_each_other(client):
    import threading

    tags.write_user_text("".join(f"old{n}\n" for n in range(20)))
    jobs = [threading.Thread(target=tags.append_user_lines, args=([f"new{n}"],)) for n in range(20)]
    jobs += [threading.Thread(target=tags.remove_user_tags, args=([f"old{n}"],)) for n in range(20)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    assert sorted(tags.read_user_text().split()) == sorted(f"new{n}" for n in range(20))


def test_remove_many_no_matches_does_not_write(client, monkeypatch):
    tags.write_user_text("keep\n")
    monkeypatch.setattr(tags, "write_user_text", lambda text: pytest.fail("wrote unchanged file"))
    assert client.post("/api/tags/user/remove-many", json={"tags": ["absent", ""]}).json() == {"removed": 0}
    assert client.post("/api/tags/user/remove-many", json={"tags": []}).json() == {"removed": 0}


def test_remove_many_validates_the_list_like_add_many(client):
    for payload in ({"tags": "a"}, {"tags": [1]}, {}, {"tags": ["x"] * 501}):
        assert client.post("/api/tags/user/remove-many", json=payload).status_code == 400


def test_remove_many_uses_names_instead_of_aliases_or_replacement_targets(client):
    tags.write_user_text("source => target\nname, Character, alias\n")
    assert client.post("/api/tags/user/remove-many", json={"tags": ["target", "alias"]}).json() == {"removed": 0}
    assert client.post("/api/tags/user/remove-many", json={"tags": ["SOURCE", "NAME"]}).json() == {"removed": 2}
    assert tags.read_user_text() == ""
