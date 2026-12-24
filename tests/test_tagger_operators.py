"""The tag operators, the output text and the merge rule.

Pure python -- no model, no GPU, no folder. This is where the Tagger's
behaviour is actually pinned down: the backends only decide *which* tags come
out, and everything after that happens here.
"""

import pytest

from lunar.tagger.base import TagItem, TagResult
from lunar.tagger.merge import build_output_text, merge_with_existing
from lunar.tagger.operators import ReplaceRule, TagOperators, apply_operators
from lunar.tagger.schemas import CombineConfig


def ops(**kwargs) -> TagOperators:
    return TagOperators(**kwargs)


# ---------------------------------------------------------------------------
# underscores, case
# ---------------------------------------------------------------------------
def test_underscores_become_spaces_by_default():
    assert apply_operators(["blue_eyes", "long_hair"], ops()) == [
        "blue eyes",
        "long hair",
    ]


def test_underscores_are_kept_when_turned_off():
    assert apply_operators(["blue_eyes"], ops(underscores_to_spaces=False)) == [
        "blue_eyes"
    ]


def test_lowercase_is_off_by_default():
    assert apply_operators(["Blue Eyes"], ops()) == ["Blue Eyes"]


def test_lowercase_folds_every_tag():
    assert apply_operators(["Blue Eyes", "SOLO"], ops(lowercase=True)) == [
        "blue eyes",
        "solo",
    ]


# ---------------------------------------------------------------------------
# replace rules
# ---------------------------------------------------------------------------
def test_replace_is_case_insensitive_by_default():
    rule = ReplaceRule(find="girl", replace="woman")
    assert apply_operators(["1Girl"], ops(replace_rules=[rule])) == ["1woman"]


def test_replace_honours_case_sensitive():
    rule = ReplaceRule(find="girl", replace="woman", case_sensitive=True)
    assert apply_operators(["1Girl", "1girl"], ops(replace_rules=[rule])) == [
        "1Girl",
        "1woman",
    ]


def test_replace_can_use_a_regex():
    rule = ReplaceRule(find=r"^\d+", replace="one ", regex=True)
    assert apply_operators(["1girl"], ops(replace_rules=[rule])) == ["one girl"]


def test_a_broken_regex_leaves_the_tag_alone_rather_than_failing():
    rule = ReplaceRule(find="(unclosed", replace="x", regex=True)
    assert apply_operators(["1girl"], ops(replace_rules=[rule])) == ["1girl"]


def test_replace_runs_after_underscores_are_converted():
    rule = ReplaceRule(find="blue eyes", replace="green eyes")
    assert apply_operators(["blue_eyes"], ops(replace_rules=[rule])) == ["green eyes"]


def test_an_empty_find_is_ignored():
    rule = ReplaceRule(find="", replace="junk")
    assert apply_operators(["solo"], ops(replace_rules=[rule])) == ["solo"]


# ---------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------
def test_remove_matches_a_substring():
    assert apply_operators(
        ["solo", "watermark", "web address"], ops(remove_tags=["water"])
    ) == ["solo", "web address"]


def test_remove_is_case_insensitive_by_default():
    assert apply_operators(["Watermark"], ops(remove_tags=["watermark"])) == []


def test_remove_honours_case_sensitive():
    assert apply_operators(
        ["Watermark"], ops(remove_tags=["watermark"], remove_case_sensitive=True)
    ) == ["Watermark"]


def test_remove_can_use_a_regex():
    assert apply_operators(
        ["1girl", "2girls", "solo"], ops(remove_tags=[r"^\d"], remove_regex=True)
    ) == ["solo"]


def test_a_broken_remove_regex_removes_nothing():
    assert apply_operators(
        ["solo"], ops(remove_tags=["(unclosed"], remove_regex=True)
    ) == ["solo"]


# ---------------------------------------------------------------------------
# empties, dedupe
# ---------------------------------------------------------------------------
def test_empty_and_whitespace_only_tags_are_dropped():
    assert apply_operators(["solo", "", "   ", "1girl"], ops()) == ["solo", "1girl"]


def test_tags_are_stripped():
    assert apply_operators(["  solo  "], ops()) == ["solo"]


def test_dedupe_is_case_insensitive_and_keeps_the_first_spelling():
    assert apply_operators(["Solo", "solo", "SOLO"], ops()) == ["Solo"]


def test_dedupe_can_be_turned_off():
    assert apply_operators(["solo", "solo"], ops(dedupe=False)) == ["solo", "solo"]


def test_dedupe_sees_through_the_underscore_conversion():
    assert apply_operators(["blue_eyes", "blue eyes"], ops()) == ["blue eyes"]


# ---------------------------------------------------------------------------
# sort
# ---------------------------------------------------------------------------
def test_sort_none_keeps_the_model_order():
    assert apply_operators(["solo", "1girl", "apple"], ops(sort="none")) == [
        "solo",
        "1girl",
        "apple",
    ]


def test_sort_confidence_also_keeps_the_model_order():
    """The model already hands tags back most-confident first."""
    assert apply_operators(["solo", "apple"], ops(sort="confidence")) == [
        "solo",
        "apple",
    ]


def test_sort_alpha_is_case_insensitive():
    assert apply_operators(["solo", "Apple", "banana"], ops(sort="alpha")) == [
        "Apple",
        "banana",
        "solo",
    ]


# ---------------------------------------------------------------------------
# prepend, append, ceiling
# ---------------------------------------------------------------------------
def test_prepend_and_append_go_around_the_result():
    result = apply_operators(
        ["solo"], ops(add_tags_prepend=["masterpiece"], add_tags_append=["watermark"])
    )
    assert result == ["masterpiece", "solo", "watermark"]


def test_added_tags_survive_a_sort():
    """They are added after sorting, so they stay at the ends."""
    result = apply_operators(
        ["zebra", "apple"], ops(sort="alpha", add_tags_prepend=["zzz"])
    )
    assert result == ["zzz", "apple", "zebra"]


def test_max_tags_truncates_after_everything_else():
    result = apply_operators(
        ["a", "b", "c", "d"], ops(max_tags=2, add_tags_prepend=["first"])
    )
    assert result == ["first", "a"]


@pytest.mark.parametrize("ceiling", [None, 0])
def test_no_ceiling_keeps_everything(ceiling):
    assert apply_operators(["a", "b"], ops(max_tags=ceiling)) == ["a", "b"]


# ---------------------------------------------------------------------------
# build_output_text
# ---------------------------------------------------------------------------
def items(*names) -> list[TagItem]:
    return [TagItem(tag=name, score=0.9) for name in names]


def test_tags_only_is_one_comma_separated_line():
    result = TagResult(items=items("1girl", "solo"))
    assert build_output_text(result, CombineConfig(), ops()) == "1girl, solo"


def test_caption_only_is_the_caption():
    result = TagResult(caption="A girl standing in a field.")
    assert (
        build_output_text(result, CombineConfig(), ops())
        == "A girl standing in a field."
    )


def test_tags_first_puts_the_tag_line_before_the_caption():
    result = TagResult(items=items("1girl"), caption="A girl.")
    text = build_output_text(result, CombineConfig(order="tags_first"), ops())
    assert text == "1girl\n\nA girl."


def test_caption_first_puts_the_caption_before_the_tag_line():
    result = TagResult(items=items("1girl"), caption="A girl.")
    text = build_output_text(result, CombineConfig(order="caption_first"), ops())
    assert text == "A girl.\n\n1girl"


def test_the_separator_is_used_verbatim():
    result = TagResult(items=items("1girl"), caption="A girl.")
    text = build_output_text(result, CombineConfig(separator=" | "), ops())
    assert text == "1girl | A girl."


def test_a_caption_alone_is_not_padded_when_every_tag_is_removed():
    result = TagResult(items=items("watermark"), caption="A girl.")
    text = build_output_text(result, CombineConfig(), ops(remove_tags=["watermark"]))
    assert text == "A girl."


def test_caption_as_taglist_folds_the_caption_into_the_tags():
    result = TagResult(items=items("1girl"), caption="blue eyes, long hair")
    text = build_output_text(
        result, CombineConfig(caption_as_taglist=True), ops()
    )
    assert text == "1girl, blue eyes, long hair"


def test_caption_as_taglist_is_deduped_against_the_tags():
    result = TagResult(items=items("1girl", "solo"), caption="solo, blue eyes")
    text = build_output_text(result, CombineConfig(caption_as_taglist=True), ops())
    assert text == "1girl, solo, blue eyes"


def test_the_operators_apply_to_the_tag_line():
    result = TagResult(items=items("blue_eyes", "Blue Eyes"))
    assert build_output_text(result, CombineConfig(), ops()) == "blue eyes"


# ---------------------------------------------------------------------------
# merge_with_existing
# ---------------------------------------------------------------------------
def test_merging_into_an_empty_file_is_just_the_new_text():
    assert merge_with_existing("", "1girl, solo", ops()) == "1girl, solo"


def test_merging_into_whitespace_is_just_the_new_text():
    assert merge_with_existing("   \n ", "1girl", ops()) == "1girl"


def test_a_tag_line_is_merged_tag_by_tag_with_the_old_tags_first():
    merged = merge_with_existing("solo, sfw", "1girl, solo", ops())
    assert merged == "solo, sfw, 1girl"


def test_merging_dedupes_case_insensitively():
    assert merge_with_existing("Solo, x", "solo, 1girl", ops()) == "Solo, x, 1girl"


def test_merging_can_be_told_not_to_dedupe():
    merged = merge_with_existing("Solo, x", "solo, 1girl", ops(dedupe=False))
    assert merged == "Solo, x, solo, 1girl"


def test_a_multi_line_existing_file_is_kept_and_appended_to():
    merged = merge_with_existing("A long caption.\nAnother line.", "1girl", ops())
    assert merged == "A long caption.\nAnother line.\n\n1girl"


def test_a_prose_file_with_no_commas_is_appended_to_rather_than_merged():
    merged = merge_with_existing("A girl standing", "1girl, solo", ops())
    assert merged == "A girl standing\n\n1girl, solo"


def test_merging_a_tag_line_keeps_the_caption_that_follows_it():
    """Only the new text's first line is tags; the rest is carried through."""
    merged = merge_with_existing("solo, sfw", "1girl, solo\n\nA girl.", ops())
    assert merged.startswith("solo, sfw, 1girl")
    assert merged.endswith("A girl.")


def test_an_existing_file_without_a_comma_is_never_treated_as_tags():
    """One word could be a tag or the start of a sentence; appending is safe."""
    assert merge_with_existing("solo", "1girl", ops()) == "solo\n\n1girl"


def test_prepend_puts_the_new_tags_in_front_of_the_old_ones():
    merged = merge_with_existing("solo, sfw", "1girl, solo", ops(), "prepend")
    assert merged == "1girl, solo, sfw"


def test_prepend_puts_the_new_text_above_a_prose_file():
    merged = merge_with_existing("A girl standing", "1girl, solo", ops(), "prepend")
    assert merged == "1girl, solo\n\nA girl standing"


def test_prepend_still_carries_the_caption_that_follows_the_tag_line():
    merged = merge_with_existing("solo, sfw", "1girl\n\nA girl.", ops(), "prepend")
    assert merged.startswith("1girl, solo, sfw")
    assert merged.endswith("A girl.")
