"""Seeds and noise. These run on the CPU generator so they are deterministic
everywhere, including on a machine with no GPU."""

import pytest

torch = pytest.importorskip("torch")

from lunar.engine import noise  # noqa: E402

SHAPE = (1, 4, 16, 16)


def make(seed=1234, **kwargs):
    spec = noise.SeedSpec(seed=seed, **kwargs).resolved()
    return noise.make_noise(SHAPE, spec, rng_source="cpu", device="cpu")


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------
def test_the_same_seed_gives_the_same_noise():
    assert torch.equal(make(42), make(42))


def test_a_different_seed_gives_different_noise():
    assert not torch.equal(make(42), make(43))


def test_noise_has_the_requested_shape():
    assert tuple(make().shape) == SHAPE


def test_noise_looks_like_a_standard_normal():
    big = noise.make_noise(
        (1, 4, 128, 128),
        noise.SeedSpec(seed=7).resolved(),
        rng_source="cpu",
        device="cpu",
    )
    assert float(big.mean()) == pytest.approx(0.0, abs=0.02)
    assert float(big.std()) == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------
# batches
# ---------------------------------------------------------------------------
def test_a_batch_uses_consecutive_seeds():
    spec = noise.SeedSpec(seed=100).resolved()
    batch = noise.make_noise((3, 4, 16, 16), spec, rng_source="cpu", device="cpu")
    for index in range(3):
        single = noise.make_noise(
            (1, 4, 16, 16),
            noise.SeedSpec(seed=100 + index).resolved(),
            rng_source="cpu",
            device="cpu",
        )
        assert torch.equal(batch[index : index + 1], single), index


def test_batch_seeds_are_listed_for_infotext():
    spec = noise.SeedSpec(seed=500).resolved()
    assert noise.batch_seeds(spec, 4) == [500, 501, 502, 503]


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------
def test_minus_one_picks_a_real_seed():
    resolved = noise.SeedSpec(seed=-1).resolved()
    assert 0 <= resolved.seed <= noise.MAX_SEED


def test_an_explicit_seed_is_left_alone():
    assert noise.SeedSpec(seed=99, subseed=7).resolved().seed == 99


def test_ensd_shifts_both_seeds():
    spec = noise.SeedSpec(seed=10, subseed=20).resolved()
    shifted = noise.apply_ensd(spec, 31337)
    assert (shifted.seed, shifted.subseed) == (31347, 31357)


def test_ensd_zero_changes_nothing():
    spec = noise.SeedSpec(seed=10).resolved()
    assert noise.apply_ensd(spec, 0) is spec


# ---------------------------------------------------------------------------
# variation seeds
# ---------------------------------------------------------------------------
def test_strength_zero_is_the_original_noise():
    plain = make(1, subseed=2, subseed_strength=0.0)
    assert torch.equal(plain, make(1))


def test_a_variation_seed_changes_the_noise():
    varied = make(1, subseed=2, subseed_strength=0.5)
    assert not torch.equal(varied, make(1))


def test_strength_one_is_the_variation_seed_itself():
    # slerp(a, b, 1) == b, so full strength must equal the subseed's own noise
    varied = make(1, subseed=2, subseed_strength=1.0)
    direct = make(2)
    assert torch.allclose(varied, direct, atol=1e-4)


def test_slerp_keeps_the_magnitude_roughly_constant():
    # this is the whole point of slerp over lerp
    plain = make(1)
    varied = make(1, subseed=2, subseed_strength=0.5)
    assert float(varied.std()) == pytest.approx(float(plain.std()), rel=0.05)


def test_variation_is_reproducible():
    assert torch.equal(
        make(1, subseed=2, subseed_strength=0.3),
        make(1, subseed=2, subseed_strength=0.3),
    )


# ---------------------------------------------------------------------------
# resize from
# ---------------------------------------------------------------------------
def test_resize_from_a_larger_size_crops_the_centre():
    spec = noise.SeedSpec(
        seed=5, seed_resize_from_w=256, seed_resize_from_h=256
    ).resolved()
    out = noise.make_noise((1, 4, 16, 16), spec, rng_source="cpu", device="cpu")
    assert tuple(out.shape) == (1, 4, 16, 16)

    source = noise.make_noise(
        (1, 4, 32, 32), noise.SeedSpec(seed=5).resolved(), rng_source="cpu", device="cpu"
    )
    assert torch.equal(out, source[:, :, 8:24, 8:24])


def test_resize_from_a_smaller_size_pads_with_zeros():
    spec = noise.SeedSpec(
        seed=5, seed_resize_from_w=64, seed_resize_from_h=64
    ).resolved()
    out = noise.make_noise((1, 4, 16, 16), spec, rng_source="cpu", device="cpu")
    assert tuple(out.shape) == (1, 4, 16, 16)
    assert float(out[0, 0, 0, 0]) == 0.0  # outside the 8x8 centre


def test_resize_from_the_same_size_is_a_no_op():
    spec = noise.SeedSpec(
        seed=5, seed_resize_from_w=128, seed_resize_from_h=128
    ).resolved()
    out = noise.make_noise((1, 4, 16, 16), spec, rng_source="cpu", device="cpu")
    assert torch.equal(out, make(5))


# ---------------------------------------------------------------------------
# RNG source
# ---------------------------------------------------------------------------
def test_nv_is_documented_as_falling_back_to_cpu():
    spec = noise.SeedSpec(seed=3).resolved()
    assert torch.equal(
        noise.make_noise(SHAPE, spec, rng_source="nv", device="cpu"),
        noise.make_noise(SHAPE, spec, rng_source="cpu", device="cpu"),
    )


def test_an_unknown_rng_source_does_not_raise():
    spec = noise.SeedSpec(seed=3).resolved()
    assert noise.make_noise(SHAPE, spec, rng_source="wat", device="cpu") is not None
