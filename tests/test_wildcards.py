"""Wildcards: the pure expansion, per-card seeds, the per-image split, and the store.

``config`` is pointed at a tmp folder, so nothing here reads or writes the real
``config/wildcards.json``. No torch: the split is checked on stand-in
dataclasses shaped like the request and the seed spec.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.engine import wildcards as engine
from lunar.server import wildcards as store
from lunar.server.app import create_app

COLORS = {"Color": ["red", "green", "blue", "gold", "teal"]}


# --- expand -----------------------------------------------------------------
def test_a_known_name_becomes_one_of_its_words():
    text, unknown = engine.expand("a __Color__ cat", COLORS, 7)
    assert unknown == []
    word = text[len("a ") : -len(" cat")]
    assert word in COLORS["Color"]


def test_the_same_seed_always_draws_the_same_word():
    assert engine.expand("__Color__", COLORS, 123) == engine.expand("__Color__", COLORS, 123)


def test_different_seeds_draw_across_the_list():
    words = {engine.expand("__Color__", COLORS, seed)[0] for seed in range(60)}
    assert len(words) > 1
    assert words <= set(COLORS["Color"])


def test_the_draw_does_not_touch_the_global_rng():
    random.seed(5)
    before = random.random()
    random.seed(5)
    engine.expand("__Color__ __Color__", COLORS, 1)
    assert random.random() == before


def test_the_global_rng_does_not_move_the_draw():
    random.seed(1)
    first = engine.expand("__Color__", COLORS, 42)
    random.seed(999)
    random.random()
    assert engine.expand("__Color__", COLORS, 42) == first


def test_names_match_in_any_case():
    text, unknown = engine.expand("__color__", COLORS, 3)
    assert unknown == [] and text in COLORS["Color"]


def test_an_unknown_name_is_left_as_written_and_returned_once():
    text, unknown = engine.expand("__Nope__ and __Nope__ and __Color__", COLORS, 3)
    assert text.startswith("__Nope__ and __Nope__ and ")
    assert unknown == ["Nope"]


def test_two_wildcards_draw_independently_of_each_other():
    lists = {"A": [str(n) for n in range(50)], "B": [str(n) for n in range(50)]}
    pairs = [engine.expand("__A__ __B__", lists, seed)[0].split() for seed in range(20)]
    assert any(a != b for a, b in pairs)


def test_one_name_twice_in_a_prompt_draws_different_words():
    for seed in range(30):
        text, _ = engine.expand("__Color__ / __Color__", COLORS, seed)
        left, right = text.split(" / ")
        assert left != right


def test_repeats_draw_without_replacement_then_start_over():
    lists = {"Few": ["a", "b", "c"]}
    text, _ = engine.expand(" ".join(["__Few__"] * 6), lists, 9)
    words = text.split()
    assert sorted(words[:3]) == ["a", "b", "c"]
    assert sorted(words[3:]) == ["a", "b", "c"]


def test_a_word_listed_twice_is_not_drawn_twice_before_the_rest():
    lists = {"Dup": ["red", "red", "blue"]}
    for seed in range(40):
        text, _ = engine.expand("__Dup__ __Dup__", lists, seed)
        assert sorted(text.split()) == ["blue", "red"]


def test_a_single_use_draws_what_choice_always_drew():
    for seed in range(40):
        expected = random.Random(f"{seed}:color").choice(COLORS["Color"])
        assert engine.expand("__Color__", COLORS, seed)[0] == expected


# --- per-card seeds ------------------------------------------------------------
SEEDED = {"Color": {"words": COLORS["Color"], "seed": 77}}


def test_a_card_with_its_own_seed_draws_the_same_words_on_every_image():
    drawn = {engine.expand("__Color__, __Color__", SEEDED, seed)[0] for seed in range(25)}
    assert len(drawn) == 1
    assert drawn == {engine.expand("__Color__, __Color__", COLORS, 77)[0]}


def test_a_null_seed_card_is_random_like_a_plain_list():
    random_card = {"Color": {"words": COLORS["Color"], "seed": None}}
    for seed in range(10):
        assert engine.expand("__Color__", random_card, seed) == engine.expand(
            "__Color__", COLORS, seed
        )


def test_seeded_and_random_cards_mix_in_one_prompt():
    lists = {"Color": {"words": COLORS["Color"], "seed": 5}, "N": [str(n) for n in range(40)]}
    results = [engine.expand("__Color__ __N__", lists, seed)[0].split() for seed in range(20)]
    assert len({color for color, _ in results}) == 1
    assert len({number for _, number in results}) > 1


def test_a_seeded_draw_does_not_touch_the_global_rng():
    random.seed(3)
    before = random.random()
    random.seed(3)
    engine.expand("__Color__ __Color__", SEEDED, 1)
    assert random.random() == before


def test_the_split_uses_a_card_seed_for_every_image():
    request = Request(prompt="a __Color__ cat", batch_size=4, wildcards=SEEDED)
    runs = engine.split_batch(request, Spec(), 100)
    assert len({one.prompt for one, _, _ in runs}) == 1


def test_lora_and_attention_syntax_survive():
    text, _ = engine.expand("(__Color__:1.2), <lora:my_lora:0.8>, [x|y]", COLORS, 4)
    assert text.endswith(", <lora:my_lora:0.8>, [x|y]")
    assert text.startswith("(") and text.split(":")[0][1:] in COLORS["Color"]


def test_a_plain_prompt_is_untouched():
    assert engine.expand("a cat, best quality", COLORS, 1) == ("a cat, best quality", [])
    assert engine.expand("", COLORS, 1) == ("", [])
    assert not engine.has_wildcards("snake_case_word and _single_")


def test_an_empty_list_counts_as_unknown():
    assert engine.expand("__Empty__", {"Empty": ["", "  "]}, 1) == ("__Empty__", ["Empty"])


# --- per-image split ---------------------------------------------------------
@dataclass
class Spec:
    seed: int = 100
    subseed: int = 500


@dataclass
class Request:
    prompt: str = "a cat"
    negative_prompt: str = ""
    hr_prompt: str = ""
    hr_negative_prompt: str = ""
    batch_size: int = 3
    wildcards: dict = field(default_factory=dict)


def test_no_wildcards_keeps_the_batch_as_one_run():
    request, spec = Request(), Spec()
    runs = engine.split_batch(request, spec, 100)
    assert runs == [(request, spec, [])]
    assert runs[0][0] is request and runs[0][1] is spec


def test_wildcards_split_the_batch_one_image_per_run():
    request = Request(
        prompt="a __Color__ cat",
        negative_prompt="no __Color__",
        hr_prompt="hires __Color__",
        wildcards=COLORS,
    )
    runs = engine.split_batch(request, Spec(seed=100, subseed=500), 100)
    assert len(runs) == 3
    for index, (one, spec, unknown) in enumerate(runs):
        assert one.batch_size == 1
        assert (spec.seed, spec.subseed) == (100 + index, 500 + index)
        assert unknown == []
        assert "__" not in one.prompt + one.negative_prompt + one.hr_prompt
        assert one.prompt == engine.expand("a __Color__ cat", COLORS, 100 + index)[0]
        assert one.negative_prompt == engine.expand("no __Color__", COLORS, 100 + index)[0]
    # the original is not changed
    assert request.batch_size == 3 and request.prompt == "a __Color__ cat"


def test_the_wildcard_seed_is_the_image_seed_not_the_shifted_noise_seed():
    request = Request(prompt="__Color__", batch_size=1, wildcards=COLORS)
    # ENSD has moved the noise seed; the words follow the image's own seed
    runs = engine.split_batch(request, Spec(seed=131, subseed=531), 100)
    assert runs[0][0].prompt == engine.expand("__Color__", COLORS, 100)[0]
    assert runs[0][1].seed == 131


def test_unknown_names_come_back_with_every_run():
    request = Request(prompt="__Missing__ cat", batch_size=2, wildcards=COLORS)
    runs = engine.split_batch(request, Spec(), 0)
    assert [unknown for _, _, unknown in runs] == [["Missing"], ["Missing"]]
    assert all(one.prompt == "__Missing__ cat" for one, _, _ in runs)


# --- store -------------------------------------------------------------------
@pytest.fixture
def config(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    monkeypatch.setattr(paths, "CONFIG_DIR", folder)
    return folder


def test_nothing_stored_reads_as_empty(config):
    assert store.read() == [] and store.lists() == {}


def test_replace_cleans_and_keeps_order(config):
    saved = store.replace(
        [
            {"name": "Color", "words": [" red ", "", "deep   blue"]},
            {"name": "pose_2", "words": "sitting, standing ,"},
        ]
    )
    assert saved == [
        {"name": "Color", "words": ["red", "deep blue"]},
        {"name": "pose_2", "words": ["sitting", "standing"]},
    ]
    assert store.read() == saved
    assert store.lists() == {"Color": ["red", "deep blue"], "pose_2": ["sitting", "standing"]}
    raw = json.loads((config / "wildcards.json").read_text(encoding="utf-8"))
    assert raw["wildcards"] == saved


@pytest.mark.parametrize("name", ["", "has space", "dash-name", "dot.name", "__x__ y", "é"])
def test_a_bad_name_is_refused(config, name):
    with pytest.raises(ValueError):
        store.replace([{"name": name, "words": ["a"]}])
    assert not (config / "wildcards.json").exists()


def test_a_duplicate_name_in_any_case_is_refused(config):
    store.replace([{"name": "Color", "words": ["red"]}])
    with pytest.raises(ValueError, match="already"):
        store.replace([{"name": "Color", "words": ["red"]}, {"name": "COLOR", "words": ["x"]}])
    assert store.lists() == {"Color": ["red"]}


def test_a_wildcard_without_words_is_refused(config):
    with pytest.raises(ValueError):
        store.replace([{"name": "Empty", "words": [" ", ""]}])


def test_a_broken_file_reads_as_empty_and_bad_entries_are_skipped(config):
    (config / "wildcards.json").write_text("{not json", encoding="utf-8")
    assert store.read() == []
    (config / "wildcards.json").write_text(
        json.dumps(
            {
                "wildcards": [
                    {"name": "ok", "words": ["a"]},
                    {"name": "bad name", "words": ["b"]},
                    {"name": "OK", "words": ["dup"]},
                    "junk",
                ]
            }
        ),
        encoding="utf-8",
    )
    assert store.read() == [{"name": "ok", "words": ["a"]}]


def test_a_seed_is_stored_and_a_random_card_has_no_seed_key(config):
    saved = store.replace(
        [
            {"name": "Color", "words": ["red", "blue"], "seed": 42},
            {"name": "Pose", "words": ["sit"], "seed": None},
            {"name": "Mood", "words": ["calm"], "seed": ""},
            {"name": "Hair", "words": ["long"], "seed": -1},
            {"name": "Eyes", "words": ["green"], "seed": "7"},
        ]
    )
    assert saved == [
        {"name": "Color", "words": ["red", "blue"], "seed": 42},
        {"name": "Pose", "words": ["sit"]},
        {"name": "Mood", "words": ["calm"]},
        {"name": "Hair", "words": ["long"]},
        {"name": "Eyes", "words": ["green"], "seed": 7},
    ]
    assert store.read() == saved
    assert store.lists() == {
        "Color": {"words": ["red", "blue"], "seed": 42},
        "Pose": ["sit"],
        "Mood": ["calm"],
        "Hair": ["long"],
        "Eyes": {"words": ["green"], "seed": 7},
    }


@pytest.mark.parametrize("seed", [1.5, "x", True, -2, 2**53])
def test_a_bad_seed_is_refused(config, seed):
    with pytest.raises(ValueError):
        store.replace([{"name": "Color", "words": ["red"], "seed": seed}])
    assert not (config / "wildcards.json").exists()


def test_an_old_file_without_seeds_loads_unchanged(config):
    old = {"wildcards": [{"name": "Color", "words": ["red", "blue"]}]}
    (config / "wildcards.json").write_text(json.dumps(old), encoding="utf-8")
    assert store.read() == old["wildcards"]
    assert store.lists() == {"Color": ["red", "blue"]}


def test_a_bad_seed_on_disk_loses_only_the_seed(config):
    (config / "wildcards.json").write_text(
        json.dumps({"wildcards": [{"name": "Color", "words": ["red"], "seed": "junk"}]}),
        encoding="utf-8",
    )
    assert store.read() == [{"name": "Color", "words": ["red"]}]


def test_routes_read_and_replace(config):
    with TestClient(create_app(start_worker=False)) as client:
        assert client.get("/api/wildcards").json() == {"wildcards": []}
        body = client.put(
            "/api/wildcards", json={"wildcards": [{"name": "Color", "words": ["red", "blue"]}]}
        ).json()
        assert body["wildcards"] == [{"name": "Color", "words": ["red", "blue"]}]
        bad = client.put(
            "/api/wildcards",
            json={"wildcards": [{"name": "A", "words": ["x"]}, {"name": "a", "words": ["y"]}]},
        )
        assert bad.status_code == 422
        bad = client.put("/api/wildcards", json={"wildcards": [{"name": "no way", "words": ["x"]}]})
        assert bad.status_code == 422
        assert client.get("/api/wildcards").json()["wildcards"][0]["name"] == "Color"
        body = client.put(
            "/api/wildcards",
            json={"wildcards": [{"name": "Color", "words": ["red"], "seed": 9}]},
        ).json()
        assert body["wildcards"] == [{"name": "Color", "words": ["red"], "seed": 9}]
        assert client.get("/api/wildcards").json()["wildcards"][0]["seed"] == 9
        bad = client.put(
            "/api/wildcards", json={"wildcards": [{"name": "C", "words": ["x"], "seed": "no"}]}
        )
        assert bad.status_code == 422
