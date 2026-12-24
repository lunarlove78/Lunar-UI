"""A1111 prompt syntax: emphasis, editing, alternation, BREAK, LoRA."""

import pytest

from lunar.engine import prompt


# ---------------------------------------------------------------------------
# emphasis
# ---------------------------------------------------------------------------
def weights(text):
    return prompt.parse_attention(text)


def test_round_brackets_boost_by_one_tenth():
    assert weights("a (b) c") == [("a ", 1.0), ("b", 1.1), (" c", 1.0)]


def test_square_brackets_reduce():
    segments = weights("a [b] c")
    assert segments[1][0] == "b"
    assert segments[1][1] == pytest.approx(1 / 1.1, rel=1e-4)


def test_explicit_weight_wins_over_the_bracket_default():
    assert weights("(b:1.5)") == [("b", 1.5)]


def test_nesting_multiplies():
    assert weights("((x))") == [("x", pytest.approx(1.21, rel=1e-6))]


def test_nested_explicit_weights_multiply_too():
    segments = dict((text.strip(), weight) for text, weight in weights("(a (b:1.3) c:2.0)"))
    assert segments["a"] == pytest.approx(2.0)
    assert segments["b"] == pytest.approx(2.6)
    assert segments["c"] == pytest.approx(2.0)


def test_escaped_brackets_are_literal_text():
    assert weights(r"a \(b\) c") == [("a (b) c", 1.0)]


def test_unbalanced_brackets_do_not_raise():
    assert weights("a (b c") == [("a b c", 1.0)]
    assert weights("a) b")[0][0].startswith("a")


def test_negative_weights_are_allowed():
    assert weights("(x:-1.0)") == [("x", -1.0)]


# ---------------------------------------------------------------------------
# prompt editing
# ---------------------------------------------------------------------------
def test_plain_prompt_has_exactly_one_schedule_entry():
    assert prompt.parse_schedules("a cat", 20) == [(20, "a cat")]


def test_swap_at_a_fraction():
    assert prompt.parse_schedules("a [b:c:0.5] d", 10) == [
        (5, "a b d"),
        (10, "a c d"),
    ]


def test_swap_at_an_absolute_step():
    assert prompt.parse_schedules("[a:b:3]", 10) == [(3, "a"), (10, "b")]


def test_removal_form():
    assert prompt.parse_schedules("[a::8]", 10) == [(8, "a"), (10, "")]


def test_addition_form():
    assert prompt.parse_schedules("[:b:0.4]", 10) == [(4, ""), (10, "b")]


def test_alternation_cycles_every_step():
    schedule = prompt.parse_schedules("[a|b|c]", 6)
    assert [text for _, text in schedule] == ["a", "b", "c", "a", "b", "c"]


def test_deemphasis_brackets_survive_into_the_attention_stage():
    # "[soft]" is not editing, so it must reach parse_attention intact.
    (_, text), = prompt.parse_schedules("a [soft] b", 10)
    assert text == "a [soft] b"
    assert prompt.parse_attention(text)[1][1] == pytest.approx(1 / 1.1, rel=1e-4)


def test_two_edits_produce_three_segments():
    assert prompt.parse_schedules("[a:b:0.3] [c::0.7]", 10) == [
        (3, "a c"),
        (7, "b c"),
        (10, "b "),
    ]


def test_nested_editing_resolves_inside_out():
    schedule = prompt.parse_schedules("[[a:b:0.25]:c:0.75]", 8)
    assert schedule == [(2, "a"), (6, "b"), (8, "c")]


def test_identical_consecutive_renders_are_merged():
    # both edits flip at the same step, so there are two segments, not three
    assert len(prompt.parse_schedules("[a:b:0.5] [c:d:0.5]", 10)) == 2


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------
def test_single_weight_lora():
    text, specs = prompt.extract_loras("a <lora:foo:0.8> b")
    assert specs == [prompt.LoraSpec("foo", 0.8, 0.8)]
    assert "lora" not in text


def test_separate_unet_and_te_weights():
    _, specs = prompt.extract_loras("<lora:bar:0.5:0.2>")
    assert specs == [prompt.LoraSpec("bar", 0.5, 0.2)]


def test_lora_without_a_weight_defaults_to_one():
    _, specs = prompt.extract_loras("<lora:q>")
    assert specs == [prompt.LoraSpec("q", 1.0, 1.0)]


def test_lyco_is_accepted_as_a_synonym():
    _, specs = prompt.extract_loras("<lyco:z:0.3>")
    assert specs[0].name == "z"


def test_several_loras_keep_their_order():
    _, specs = prompt.extract_loras("<lora:a:1> mid <lora:b:2>")
    assert [s.name for s in specs] == ["a", "b"]


def test_a_prompt_with_no_lora_is_returned_unchanged():
    text, specs = prompt.extract_loras("just words")
    assert (text, specs) == ("just words", [])


# ---------------------------------------------------------------------------
# BREAK / chunking
# ---------------------------------------------------------------------------
class FakeTokenizer:
    """Enough of comfy's SDTokenizer to exercise the chunker without a model."""

    start_token = 49406
    end_token = 49407
    pad_token = 49407
    max_length = 77
    tokens_start = 1
    tokenizer_adds_end_token = True
    embedding_directory = None
    embedding_identifier = "embedding:"

    def __init__(self):
        # comfy holds the HuggingFace tokenizer on `.tokenizer`
        self.tokenizer = self._encode

    @staticmethod
    def _encode(word):
        # one id per character, plus the start/end the real tokenizer adds
        return {"input_ids": [0] + [ord(c) for c in word.strip()] + [1]}


def test_break_starts_a_new_chunk():
    chunks = prompt.tokenize_weighted(FakeTokenizer(), "ab BREAK cd")
    assert len(chunks) == 2
    assert all(len(chunk) == 77 for chunk in chunks)


def test_long_prompts_wrap_at_seventy_five_tokens():
    chunks = prompt.tokenize_weighted(FakeTokenizer(), "x" * 200)
    assert len(chunks) == 3
    assert all(len(chunk) == 77 for chunk in chunks)


def test_weights_ride_along_with_the_tokens():
    chunks = prompt.tokenize_weighted(FakeTokenizer(), "a (b:1.5)")
    found = {round(weight, 3) for _, weight in chunks[0]}
    assert 1.5 in found


def test_every_chunk_is_wrapped_in_start_and_end_tokens():
    chunk = prompt.tokenize_weighted(FakeTokenizer(), "hello")[0]
    assert chunk[0][0] == FakeTokenizer.start_token
    assert FakeTokenizer.end_token in [token for token, _ in chunk]


# ---------------------------------------------------------------------------
# clip skip / arch floor
# ---------------------------------------------------------------------------
class FakeClip:
    """Records which CLIP layer encode() asked for."""

    def __init__(self):
        self.layer = None

    def clone(self):
        return self

    def clip_layer(self, layer):
        self.layer = layer


def _layer_for(clip_skip, min_clip_skip):
    """encode() with the actual text encoding stubbed out."""
    clip = FakeClip()
    original = prompt.encode_chunks
    prompt.encode_chunks = lambda *args, **kwargs: (None, None)
    try:
        prompt.encode(
            clip,
            "a prompt",
            steps=1,
            clip_skip=clip_skip,
            min_clip_skip=min_clip_skip,
        )
    finally:
        prompt.encode_chunks = original
    return clip.layer


def test_sdxl_clip_skip_one_still_uses_the_penultimate_layer():
    assert _layer_for(1, 2) == -2


def test_a_deeper_clip_skip_is_respected_above_the_floor():
    assert _layer_for(3, 2) == -3


def test_sd15_clip_skip_one_uses_the_last_layer():
    assert _layer_for(1, 1) == -1


def test_builtin_archs_carry_the_right_clip_skip_floor():
    from lunar.engine import archs

    floors = {spec.name: spec.min_clip_skip for spec in archs.BUILTIN_ARCHS}
    assert floors["sdxl"] == 2
    assert floors["sdxl_refiner"] == 2
    assert floors["sd15"] == 1


def test_builtin_archs_chunk_their_prompts_in_seventyfives():
    from lunar.engine import archs

    sizes = {spec.name: spec.chunk_tokens for spec in archs.BUILTIN_ARCHS}
    assert sizes == {
        "sdxl": 75,
        "sdxl_refiner": 75,
        "sd15": 75,
        # Anima's text encoder is not CLIP and does not chunk at all, so
        # BREAK has nothing to end and the prompt box draws no chunk marks.
        "anima": None,
    }
    # the honest "unknown" fallback chunks the same way, and says so
    info = archs.ArchInfo(name="x", label="X", prediction="eps", ztsnr=False)
    assert info.chunk_tokens == 75
    assert info.as_dict()["chunk_tokens"] == 75


# ---------------------------------------------------------------------------
# text encoders that are not CLIP
# ---------------------------------------------------------------------------
def test_a_non_clip_text_encoder_is_not_layer_skipped():
    """Anima's Qwen3 has no CLIP layers, so clip_layer() must not be called."""
    clip = FakeClip()
    original = prompt.encode_chunks
    prompt.encode_chunks = lambda *args, **kwargs: (None, None)
    try:
        prompt.encode(
            clip,
            "a prompt",
            steps=1,
            clip_skip=4,
            min_clip_skip=1,
            supports_clip_skip=False,
        )
    finally:
        prompt.encode_chunks = original
    assert clip.layer is None


def test_the_extra_conditioning_keys_a_text_encoder_produces_survive():
    """Anima's encoder hands back t5xxl ids; dropping them breaks the model."""
    clip = FakeClip()
    original = prompt.encode_chunks
    prompt.encode_chunks = lambda *args, **kwargs: (
        "cond",
        {"pooled_output": None, "t5xxl_ids": [1, 2, 3]},
    )
    try:
        conditioning = prompt.encode(
            clip, "a prompt", steps=1, supports_clip_skip=False
        )
    finally:
        prompt.encode_chunks = original

    assert len(conditioning) == 1
    cond, extra = conditioning[0]
    assert cond == "cond"
    assert extra["t5xxl_ids"] == [1, 2, 3]
    assert extra["pooled_output"] is None


def test_a_bare_pooled_tensor_still_becomes_the_extra_dict():
    """The CLIP path returns (cond, pooled) and must keep working."""
    clip = FakeClip()
    original = prompt.encode_chunks
    prompt.encode_chunks = lambda *args, **kwargs: ("cond", "pooled")
    try:
        conditioning = prompt.encode(clip, "a prompt", steps=1)
    finally:
        prompt.encode_chunks = original
    assert conditioning[0][1] == {"pooled_output": "pooled"}
