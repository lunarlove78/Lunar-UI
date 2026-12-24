"""Borrowed LoRA previews from the browser index, and the Skip flag.

Both are pure: the first is text work over index rows, the second a flag the
sampler callback reads. Neither needs a worker or a model.
"""

import threading

import pytest
from fastapi.testclient import TestClient

from lunar.browser import lorapreview
from lunar.engine import perf
from lunar.server.app import create_app


# ---------------------------------------------------------------------------
# which LoRAs a picture used
# ---------------------------------------------------------------------------
def test_names_come_from_tags_and_from_the_hash_line():
    assert lorapreview.names_in("a cat <lora:Foo_v2:0.8>, <LYCO:sub/Bar:1>") == {
        "foo_v2",
        "bar",
    }
    text = 'a cat\nSteps: 20, Lora hashes: "Foo_v2: abc123, baz.safetensors: def456", Seed: 1'
    assert lorapreview.names_in(text) == {"foo_v2", "baz"}
    assert lorapreview.names_in(None) == set()
    assert lorapreview.names_in("no networks here") == set()


def test_a_tag_and_its_own_hash_are_one_lora():
    text = 'x <lora:Foo:1>\nSteps: 20, Lora hashes: "Foo: abc"'
    assert lorapreview.names_in(text) == {"foo"}


def test_the_newest_picture_with_only_that_lora_wins():
    rows = [
        {"id": 9, "infotext": "<lora:a:1> <lora:b:1>", "prompt": ""},  # two: no
        {"id": 8, "infotext": "<lora:a:1>", "prompt": ""},  # newest with a alone
        {"id": 7, "infotext": None, "prompt": "<lora:b:0.5>"},
        {"id": 6, "infotext": "<lora:a:1>", "prompt": ""},  # older
        {"id": 5, "infotext": "plain", "prompt": ""},
    ]
    assert lorapreview.latest_single(rows) == {"a": 8, "b": 7}


# ---------------------------------------------------------------------------
# skip
# ---------------------------------------------------------------------------
def test_skip_is_off_until_bound_and_set():
    perf.bind_skip(None)
    assert perf.skip_requested() is False
    perf.clear_skip()  # nothing bound: must not raise

    event = threading.Event()
    perf.bind_skip(event)
    try:
        assert perf.skip_requested() is False
        event.set()
        assert perf.skip_requested() is True
        perf.clear_skip()
        assert perf.skip_requested() is False and not event.is_set()
    finally:
        perf.bind_skip(None)


def test_skip_carries_the_picture_so_far():
    stop = perf.SkipSampling("latent")
    assert stop.denoised == "latent"
    assert isinstance(stop, Exception)


def test_the_skip_route_answers_without_a_worker():
    with TestClient(create_app(start_worker=False)) as client:
        answer = client.post("/api/skip")
        # nothing is running to skip, which is a no, not an error
        assert answer.status_code in (200, 503)
        if answer.status_code == 200:
            assert answer.json()["ok"] is False
