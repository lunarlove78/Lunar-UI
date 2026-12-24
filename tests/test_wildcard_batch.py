"""A wildcard batch in one sampler pass: stacking each image's conditioning.

Everything here runs on small fake CPU tensors shaped like what
``prompt.encode`` returns (``[[cond, {"pooled_output": ...}], ...]``). No
model, no comfy, no GPU. The sampler check is fed a stand-in for
``comfy.k_diffusion.sampling`` so comfy is never imported.
"""

from __future__ import annotations

import sys
import types

import pytest

torch = pytest.importorskip("torch")

from lunar.engine import wildcards as engine  # noqa: E402


def cond(value: float, length: int = 77, width: int = 8, pooled: bool = True, **timing):
    extra = {"pooled_output": torch.full((1, 4), value) if pooled else None}
    extra.update(timing)
    return [torch.full((1, length, width), value), extra]


# --- stacking ------------------------------------------------------------------
def test_identical_conditioning_stays_batch_one():
    one = [cond(1.0)]
    same = [[torch.full((1, 77, 8), 1.0), {"pooled_output": torch.full((1, 4), 1.0)}]]
    out = engine.stack_conditioning([one, same, one], repeat_ok=False)
    assert out is one
    assert out[0][0].shape == (1, 77, 8)


def test_different_conditioning_stacks_along_the_batch():
    out = engine.stack_conditioning([[cond(1.0)], [cond(2.0)], [cond(3.0)]], False)
    assert out is not None and len(out) == 1
    tensor, extra = out[0]
    assert tensor.shape == (3, 77, 8)
    assert extra["pooled_output"].shape == (3, 4)
    for index, value in enumerate((1.0, 2.0, 3.0)):
        assert torch.all(tensor[index] == value)
        assert torch.all(extra["pooled_output"][index] == value)


def test_a_missing_pooled_output_stays_none():
    out = engine.stack_conditioning(
        [[cond(1.0, pooled=False)], [cond(2.0, pooled=False)]], False
    )
    assert out[0][1] == {"pooled_output": None}
    assert out[0][0].shape == (2, 77, 8)


def test_pooled_mixed_with_none_falls_back():
    assert engine.stack_conditioning([[cond(1.0)], [cond(2.0, pooled=False)]], False) is None


def test_pooled_of_different_shapes_falls_back():
    a, b = cond(1.0), cond(2.0)
    b[1]["pooled_output"] = torch.zeros(1, 5)
    assert engine.stack_conditioning([[a], [b]], False) is None


def test_different_lengths_pad_by_repeat_to_the_lcm():
    short, long = cond(1.0, length=77), cond(2.0, length=154)
    out = engine.stack_conditioning([[short], [long]], repeat_ok=True)
    tensor = out[0][0]
    assert tensor.shape == (2, 154, 8)
    # the short one is the same tokens twice over, as comfy pads it
    assert torch.equal(tensor[0, :77], tensor[0, 77:])
    assert torch.all(tensor[0] == 1.0) and torch.all(tensor[1] == 2.0)


def test_different_lengths_fall_back_when_repeat_is_not_allowed():
    assert engine.stack_conditioning([[cond(1.0, 77)], [cond(2.0, 154)]], False) is None


def test_a_repeat_over_comfys_limit_falls_back():
    # 77 and 385 (5 x 77): a factor of 5 is over MAX_REPEAT
    assert engine.MAX_REPEAT == 4
    assert engine.stack_conditioning([[cond(1.0, 77)], [cond(2.0, 385)]], True) is None
    assert engine.stack_conditioning([[cond(1.0, 77)], [cond(2.0, 308)]], True) is not None


def test_different_entry_counts_fall_back():
    a = [cond(1.0, start_percent=0.0, end_percent=0.5), cond(1.5, start_percent=0.5, end_percent=1.0)]
    b = [cond(2.0)]
    assert engine.stack_conditioning([a, b], False) is None


def test_schedules_that_line_up_stack_entry_by_entry():
    a = [cond(1.0, start_percent=0.0, end_percent=0.5), cond(1.5, start_percent=0.5, end_percent=1.0)]
    b = [cond(2.0, start_percent=0.0, end_percent=0.5), cond(2.5, start_percent=0.5, end_percent=1.0)]
    out = engine.stack_conditioning([a, b], False)
    assert [entry[0].shape[0] for entry in out] == [2, 2]
    assert out[0][1]["start_percent"] == 0.0 and out[1][1]["end_percent"] == 1.0
    assert torch.all(out[1][0][0] == 1.5) and torch.all(out[1][0][1] == 2.5)


def test_schedules_with_different_timing_fall_back():
    a = [cond(1.0, start_percent=0.0, end_percent=0.5), cond(1.5, start_percent=0.5, end_percent=1.0)]
    b = [cond(2.0, start_percent=0.0, end_percent=0.3), cond(2.5, start_percent=0.3, end_percent=1.0)]
    assert engine.stack_conditioning([a, b], False) is None


def test_an_unknown_extra_key_falls_back():
    a, b = cond(1.0), cond(2.0)
    a[1]["t5xxl_ids"] = torch.zeros(1, 3)
    b[1]["t5xxl_ids"] = torch.zeros(1, 3)
    assert engine.stack_conditioning([[a], [b]], False) is None


def test_mismatched_extra_keys_fall_back():
    a, b = cond(1.0), cond(2.0)
    del b[1]["pooled_output"]
    assert engine.stack_conditioning([[a], [b]], False) is None


def test_a_different_width_or_batch_falls_back():
    assert engine.stack_conditioning([[cond(1.0, width=8)], [cond(2.0, width=16)]], True) is None
    a, b = cond(1.0), cond(2.0)
    b[0] = torch.zeros(2, 77, 8)
    assert engine.stack_conditioning([[a], [b]], True) is None


def test_nothing_to_stack_is_none():
    assert engine.stack_conditioning([], False) is None
    assert engine.stack_conditioning([[]], False) is None


# --- which samplers may batch -------------------------------------------------
@pytest.fixture
def fake_sampling(monkeypatch):
    """A stand-in comfy.k_diffusion.sampling with one sampler of each kind."""

    def sample_euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
        return x

    def sample_euler_ancestral(
        model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, noise_sampler=None
    ):
        return x

    sampling = types.ModuleType("comfy.k_diffusion.sampling")
    sampling.sample_euler = sample_euler
    sampling.sample_euler_ancestral = sample_euler_ancestral
    comfy = types.ModuleType("comfy")
    k_diffusion = types.ModuleType("comfy.k_diffusion")
    comfy.k_diffusion = k_diffusion
    k_diffusion.sampling = sampling
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.k_diffusion", k_diffusion)
    monkeypatch.setitem(sys.modules, "comfy.k_diffusion.sampling", sampling)
    return sampling


def test_only_samplers_without_their_own_noise_may_batch(fake_sampling):
    from lunar.engine import pipeline

    assert pipeline._deterministic_sampler("euler") is True
    assert pipeline._deterministic_sampler("uni_pc") is True
    assert pipeline._deterministic_sampler("euler_ancestral") is False
    # unknown (and ddim, which is not a k-diffusion function) stay one at a time
    assert pipeline._deterministic_sampler("ddim") is False
    assert pipeline._deterministic_sampler("made_up") is False
    assert pipeline._deterministic_sampler("") is False
