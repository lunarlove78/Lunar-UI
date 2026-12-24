"""The Taggerine backend: sizes, the vocabulary and the pick.

Nothing here loads the model: the 5 GB checkpoint is the worker's business.
What is tested is the arithmetic around it, and that the mode is wired in.
"""

from lunar.tagger import registry, schemas, store, taggerine
from lunar.tagger.schemas import TaggerConfig, TaggerineConfig


# ---------------------------------------------------------------------------
# sizes
# ---------------------------------------------------------------------------
def test_sizes_keep_the_aspect_and_land_on_the_patch_grid():
    assert taggerine.target_size(1024, 1024, 1024) == (1024, 1024)
    # long edge capped, short edge scaled with it, both multiples of 16
    assert taggerine.target_size(4000, 2000, 1024) == (1024, 512)
    width, height = taggerine.target_size(1000, 1500, 1024)
    assert height == 1024 and width % 16 == 0 and abs(width - 683) < 16


def test_a_small_image_is_not_enlarged():
    assert taggerine.target_size(500, 300, 1024) == (496, 288)


def test_a_sliver_never_drops_below_one_patch():
    assert taggerine.target_size(2000, 10, 1024) == (1024, 16)


# ---------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------
VOCAB = {
    "idx2tag": ["solo", "canine", "some artist", "silver hair", "grey hair"],
    "tag2category": {"solo": 0, "canine": 5, "some artist": 1, "silver hair": 0, "grey hair": 0},
    "tag2alias": {"silver hair": "grey hair"},
}


def test_the_vocabulary_reads_categories_and_aliases():
    tags, categories, names = taggerine.read_vocab(VOCAB)
    assert tags[1] == "canine" and categories[1] == "species"
    assert categories[2] == "artist"
    assert names[3] == "grey hair" and names[0] == "solo"


def test_a_bare_vocabulary_still_loads():
    tags, categories, names = taggerine.read_vocab({"idx2tag": ["a", "b"]})
    assert categories == ["general", "general"] and names == tags


# ---------------------------------------------------------------------------
# the pick
# ---------------------------------------------------------------------------
def picked(scored, **config):
    tags, categories, names = taggerine.read_vocab(VOCAB)
    return taggerine.pick(scored, tags, categories, names, TaggerineConfig(**config))


def test_the_threshold_and_the_order():
    items = picked([(0, 0.9), (1, 0.5), (3, 0.3)], threshold=0.4)
    assert [item.tag for item in items] == ["solo", "canine"]
    assert items[1].category == "species"


def test_artists_are_left_out_unless_asked_for():
    assert [item.tag for item in picked([(2, 0.99)])] == []
    kept = picked([(2, 0.99)], exclude_categories=[])
    assert [item.tag for item in kept] == ["some artist"]


def test_artists_have_a_threshold_of_their_own():
    scored = [(0, 0.3), (2, 0.2)]
    kept = picked(scored, exclude_categories=[], artist_threshold=0.15)
    assert [item.tag for item in kept] == ["some artist"]
    assert picked(scored, exclude_categories=[], artist_threshold=0.25) == []


def test_the_floor_follows_whether_artists_are_wanted():
    assert TaggerineConfig().floor() == 0.4
    assert TaggerineConfig(exclude_categories=[], artist_threshold=0.1).floor() == 0.1
    assert TaggerineConfig(exclude_categories=[], artist_threshold=0.6).floor() == 0.4


def test_two_tags_with_one_alias_are_one_tag_at_the_higher_score():
    items = picked([(3, 0.6), (4, 0.8)])
    assert [(item.tag, item.score) for item in items] == [("grey hair", 0.8)]
    raw = picked([(3, 0.6), (4, 0.8)], use_aliases=False)
    assert [item.tag for item in raw] == ["grey hair", "silver hair"]


def test_candidates_ignore_the_threshold_and_the_categories():
    tags, categories, names = taggerine.read_vocab(VOCAB)
    scored = [(0, 0.9), (1, 0.05), (2, 0.2), (3, 0.005)]
    items = taggerine.candidates(scored, tags, categories, names, TaggerineConfig())
    # the artist is in, the 0.05 is in, the 0.005 is under the floor
    assert [item.tag for item in items] == ["solo", "some artist", "canine"]


def test_a_merged_result_keeps_the_candidates():
    from lunar.tagger.base import TagItem, TagResult

    tagged = TagResult(items=[TagItem("a", 0.9)], candidates=[TagItem("a", 0.9)])
    captioned = TagResult(caption="words")
    merged = tagged.merge(captioned)
    assert merged.caption == "words"
    assert [item.tag for item in merged.candidates] == ["a"]
    assert TagResult().merge(captioned).candidates is None


# ---------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------
def test_the_mode_is_offered_and_names_its_backends():
    assert "taggerine" in schemas.MODES and "taggerine+caption" in schemas.MODES
    assert TaggerConfig(mode="taggerine").backends() == ("taggerine",)
    assert TaggerConfig(mode="taggerine+caption").backends() == ("taggerine", "caption")


def test_the_store_knows_what_to_fetch():
    spec = store.REPOS["taggerine"]
    assert spec["repo_id"] == "lodestones/taggerine"
    assert taggerine.CHECKPOINT in spec["required"] and taggerine.VOCAB in spec["required"]
    assert spec["allow_patterns"] == spec["required"]


def test_the_registry_builds_it_without_loading_anything():
    backend = registry._build("taggerine", TaggerConfig(mode="taggerine"), "cpu")
    assert isinstance(backend, taggerine.TaggerineBackend)
    assert registry._sub_config("taggerine", TaggerConfig()).threshold == 0.4


def test_defaults_carry_the_block():
    block = schemas.defaults_payload()["taggerine"]
    assert 0.0 <= block["threshold"] <= 1.0 and block["max_size"] >= 256
