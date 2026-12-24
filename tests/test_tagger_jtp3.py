"""The furry backend's calibrated pick and its format options.

No model and no GPU: a handful of real upstream Labels with no validation
counts, a plain-threshold Calibration built from them, and fake scores.
"""

import pytest
from pydantic import ValidationError

from lunar.tagger import jtp3
from lunar.tagger.base import TagItem
from lunar.tagger.schemas import FurryConfig
from lunar.tagger.vendor.jtp3.hydra.classification import Calibration
from lunar.tagger.vendor.jtp3.hydra.label import Label

NAMES = ("long_hair", "canine", "wolf", "fox", "signature", "safe", "explicit", "red_hair")


def make_labels():
    labels = [
        Label("long_hair", "general"),
        Label("canine", "species"),
        Label("wolf", "species", implies=["canine"]),
        Label("fox", "species", implies=["canine"]),
        Label("signature", "meta"),
        Label("safe", "meta"),
        Label("explicit", "meta"),
        Label("red_hair", "general"),
    ]
    Label.init_graph(labels)
    return labels


def calibration(threshold=0.5):
    return Calibration(make_labels(), float(threshold))


def scores(**overrides):
    base = {
        "long_hair": 0.9, "canine": 0.3, "wolf": 0.8, "fox": 0.6,
        "signature": 0.7, "safe": 0.2, "explicit": 0.95, "red_hair": 0.1,
    }
    base.update(overrides)
    return [base[name] for name in NAMES]


def pick(config, output=None, threshold=0.5):
    items = jtp3.pick_calibrated(calibration(threshold), output or scores(), config)
    return {item.tag: round(item.score, 4) for item in items}


# ---------------------------------------------------------------------------
# the pick
# ---------------------------------------------------------------------------
def test_the_plain_pick_keeps_what_clears_the_threshold_and_one_rating():
    out = pick(FurryConfig(include_rating=True))
    assert out == {"long_hair": 0.9, "wolf": 0.8, "signature": 0.7, "fox": 0.6, "explicit": 0.95}


def test_without_include_rating_no_rating_is_kept():
    out = pick(FurryConfig(include_rating=False))
    assert not {"safe", "explicit"} & set(out)


def test_the_rating_is_always_the_single_best_one():
    out = pick(FurryConfig(include_rating=True), scores(safe=0.99, explicit=0.4))
    assert out["safe"] == 0.99
    assert "explicit" not in out


def test_categories_carry_through():
    items = jtp3.pick_calibrated(calibration(), scores(), FurryConfig())
    by_tag = {item.tag: item.category for item in items}
    assert by_tag["wolf"] == "species"
    assert by_tag["signature"] == "meta"
    assert by_tag["explicit"] == "rating"


def test_inherit_lifts_an_implied_tag_to_its_best_cause():
    out = pick(FurryConfig(implications="inherit"))
    assert out["canine"] == 0.8


def test_remove_drops_what_a_kept_tag_already_implies():
    out = pick(FurryConfig(implications="remove"), scores(canine=0.55))
    assert "canine" not in out
    assert "wolf" in out


def test_excluded_categories_are_dropped_but_the_rating_rule_still_runs():
    out = pick(FurryConfig(exclude_categories=["meta"], include_rating=True))
    assert "signature" not in out
    assert out["explicit"] == 0.95


def test_excluded_tags_match_the_way_dedupe_does():
    out = pick(FurryConfig(exclude_tags="Long Hair,\n fox "))
    assert "long_hair" not in out and "fox" not in out
    assert "wolf" in out


def test_an_exclusive_group_keeps_only_its_best_tag():
    out = pick(FurryConfig(exclusive_groups="wolf fox"))
    assert "wolf" in out and "fox" not in out


def test_a_bad_exclusive_group_says_where():
    with pytest.raises(ValueError, match="furry exclusive groups: Invalid group on line 2"):
        pick(FurryConfig(exclusive_groups="wolf fox\n!: wolf fox"))


# ---------------------------------------------------------------------------
# format
# ---------------------------------------------------------------------------
def test_spaces_replace_underscores():
    items = [TagItem(tag="long_hair", score=0.9, category="general")]
    out = jtp3.format_items(items, FurryConfig(spaces=True))
    assert [item.tag for item in out] == ["long hair"]


def test_the_prefix_goes_first_and_is_never_repeated():
    items = [
        TagItem(tag="wolf", score=0.8, category="species"),
        TagItem(tag="by_someone", score=0.7, category="artist"),
    ]
    out = jtp3.format_items(items, FurryConfig(prefix="by someone, masterpiece"))
    assert [item.tag for item in out] == ["by someone", "masterpiece", "wolf"]
    assert out[0].score == 1.0


def test_no_format_options_leave_the_items_alone():
    items = [TagItem(tag="long_hair", score=0.9, category="general")]
    assert jtp3.format_items(items, FurryConfig()) == items


# ---------------------------------------------------------------------------
# the metric
# ---------------------------------------------------------------------------
def test_the_plain_threshold_is_a_float_and_the_rest_are_callables():
    assert jtp3.build_metric(FurryConfig(threshold=0.3)) == 0.3
    for mode in ("confidence", "f", "csi"):
        assert callable(jtp3.build_metric(FurryConfig(calibration=mode)))


def test_the_metric_key_tracks_only_what_the_metric_uses():
    a = FurryConfig(calibration="confidence", confidence=0.4, beta=2.0)
    b = FurryConfig(calibration="confidence", confidence=0.4, beta=3.0)
    c = FurryConfig(calibration="confidence", confidence=0.6)
    assert jtp3.metric_key(a) == jtp3.metric_key(b)
    assert jtp3.metric_key(a) != jtp3.metric_key(c)
    assert jtp3.metric_key(FurryConfig(calibration="f")) != jtp3.metric_key(
        FurryConfig(calibration="csi")
    )


def test_split_entries_reads_commas_and_lines():
    assert jtp3.split_entries(" a, b\n\nc ,, \n") == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# the config
# ---------------------------------------------------------------------------
def test_the_defaults_are_todays_plain_threshold():
    config = FurryConfig()
    assert config.plain()
    assert config.calibration == "threshold" and config.implications == "off"
    assert not config.spaces and config.prefix == ""


def test_any_extra_ask_leaves_the_plain_path():
    assert not FurryConfig(calibration="f").plain()
    assert not FurryConfig(implications="inherit").plain()
    assert not FurryConfig(exclude_tags="x").plain()
    # format options alone keep the plain pick
    assert FurryConfig(spaces=True, prefix="x").plain()


@pytest.mark.parametrize(
    "bad",
    [{"implications": "sideways"}, {"calibration": "magic"}, {"beta": 0}, {"confidence": 2}],
)
def test_bad_options_are_refused(bad):
    with pytest.raises(ValidationError):
        FurryConfig(**bad)


# ---------------------------------------------------------------------------
# the fallback, with a fake model
# ---------------------------------------------------------------------------
class FakeModel:
    """Calibrates a float; anything else fails as an uncalibrated checkpoint does."""

    def __init__(self):
        self.calls = []

    def calibrate(self, metric):
        self.calls.append(metric)
        if not isinstance(metric, float):
            raise ValueError("missing validation data")
        return Calibration(make_labels(), metric)


def test_a_checkpoint_that_cannot_be_calibrated_falls_back_to_the_threshold():
    backend = jtp3.JTP3Backend(FurryConfig(calibration="f", threshold=0.35), device="cpu")
    backend._model = FakeModel()
    first = backend._calibrated()
    assert first.get_threshold("wolf") == pytest.approx(0.35)
    # built once per metric
    assert backend._calibrated() is first
    assert len(backend._model.calls) == 2
