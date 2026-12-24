"""The "N/75" prompt token counter."""

import pytest
from fastapi.testclient import TestClient

from lunar.server import tokens
from lunar.server.app import create_app

pytestmark = pytest.mark.skipif(
    not tokens.TOKENIZER_DIR.is_dir(), reason="no vendored CLIP tokenizer"
)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def count(text, steps=20):
    body = tokens.count(text, steps)
    return {"tokens": body["tokens"], "limit": body["limit"]}


def spans(text, chunk=tokens.CHUNK_TOKENS):
    return tokens.chunk_spans(text, chunk)


def test_an_empty_prompt_is_zero_of_seventyfive():
    assert count("") == {"tokens": 0, "limit": 75}


def test_a_plain_prompt():
    # "a cat" -> two tokens, no start/end token in the count
    assert count("a cat") == {"tokens": 2, "limit": 75}


def test_emphasis_brackets_are_not_tokens():
    assert count("(a cat:1.3)")["tokens"] == count("a cat")["tokens"]
    assert count("[a cat]")["tokens"] == count("a cat")["tokens"]


def test_lora_tags_are_stripped():
    assert count("a cat <lora:foo:0.8>")["tokens"] == count("a cat")["tokens"]


def test_break_starts_a_new_chunk():
    body = count("a cat BREAK a dog")
    # the first chunk is padded to a full 75, as A1111 counts it
    assert body["tokens"] == 75 + count("a dog")["tokens"]
    assert body["limit"] == 150


def test_a_long_prompt_grows_the_limit():
    body = count("cat, " * 60)
    assert body["tokens"] > 75
    assert body["limit"] == 150


def test_a_scheduled_prompt_counts_its_longest_variant():
    short = count("a cat")["tokens"]
    long = count("a very fluffy ginger cat")["tokens"]
    scheduled = count("[a cat:a very fluffy ginger cat:0.5]")["tokens"]
    assert scheduled == long > short


@pytest.mark.parametrize(
    "text, expected",
    [
        ("masterpiece, best quality, 1girl, looking at viewer, detailed background", 14),
        ("A CAT  with   spaces\n and newlines", 7),
        ("café naïve über", 6),
        ("score_9, score_8_up, (photo:1.2), snow-covered mountain; 42 apples!", 26),
        ("日本語のテキスト", 10),
    ],
)
def test_counts_match_clip(text, expected):
    """Pinned against transformers' CLIPTokenizer on the same vocab."""
    assert tokens._tokenize(text) == expected


def test_counting_never_imports_torch():
    """The server process must stay torch-free; this is what keeps it so."""
    import subprocess
    import sys

    from lunar.core import paths

    code = (
        "import sys\n"
        "from lunar.server import tokens\n"
        "tokens.count('a cat, masterpiece BREAK a dog')\n"
        "print('torch' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(paths.ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False", result.stdout


def test_the_route_returns_tokens_and_limit(client):
    body = client.post("/api/tokens", json={"text": "a cat"}).json()
    assert body == {"tokens": 2, "limit": 75, "chunks": [[0, 5]]}


def test_the_route_defaults_the_text(client):
    assert client.post("/api/tokens", json={}).json() == {
        "tokens": 0,
        "limit": 75,
        "chunks": [],
    }


def test_the_route_passes_the_chunk_size_through(client):
    body = client.post("/api/tokens", json={"text": "a cat", "chunk": 0}).json()
    assert body == {"tokens": 2, "limit": 75, "chunks": []}


def test_the_route_rejects_a_negative_chunk_size(client):
    assert client.post(
        "/api/tokens", json={"text": "x", "chunk": -1}
    ).status_code == 422


# ---------------------------------------------------------------------------
# where the chunks fall in the text as typed
# ---------------------------------------------------------------------------
def test_a_short_prompt_is_one_span_over_the_whole_text():
    text = "a cat, masterpiece"
    assert spans(text) == [[0, len(text)]]


def test_an_empty_prompt_has_no_spans():
    assert spans("") == []
    assert spans(" \n ") == []


def test_no_chunking_when_the_size_is_zero_or_none():
    assert spans("a cat", 0) == []
    assert spans("a cat", None) == []
    assert tokens.count("a cat", 20, 0)["tokens"] == 2


def test_break_ends_a_span_after_the_keyword():
    text = "a cat BREAK a dog"
    first, second = spans(text)
    assert text[first[0] : first[1]] == "a cat BREAK"
    assert text[second[0] : second[1]] == " a dog"


def test_a_lora_tag_does_not_move_the_offsets():
    text = "a cat <lora:foo:0.8> BREAK a dog"
    first, second = spans(text)
    # the tag is stripped before counting, but the span still covers the text
    # as typed, so the tint lands where the words are
    assert text[first[0] : first[1]] == "a cat <lora:foo:0.8> BREAK"
    assert text[second[0] : second[1]] == " a dog"


def test_emphasis_syntax_does_not_move_the_offsets():
    text = "(a cat:1.2) BREAK a dog"
    first, second = spans(text)
    assert text[first[0] : first[1]] == "(a cat:1.2) BREAK"
    assert text[second[0] : second[1]] == " a dog"


def test_a_long_prompt_splits_into_two_spans():
    text = "cat, " * 60
    first, second = spans(text)
    assert first[0] == 0
    assert second[1] == len(text)
    assert first[1] == second[0]
    # the cut lands on a token boundary inside the text, not at either end
    assert 0 < first[1] < len(text)
    assert tokens._tokenize(tokens.plain_text(text[: first[1]])) == 75


def test_the_spans_partition_the_text():
    text = "one two three BREAK four (five:1.1) BREAK six"
    got = spans(text)
    assert got[0][0] == 0
    assert got[-1][1] == len(text)
    assert all(a[1] == b[0] for a, b in zip(got, got[1:]))


def test_the_route_rejects_a_silly_step_count(client):
    assert client.post(
        "/api/tokens", json={"text": "x", "steps": 0}
    ).status_code == 422
