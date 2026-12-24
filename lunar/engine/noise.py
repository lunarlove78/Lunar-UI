"""Seeds, variation seeds and the initial noise -- A1111's way.

Getting this byte-exact matters more than it looks: a seed is the only handle
people have on a result they liked, and "the same seed gives a different
image here" makes every other compatibility claim worthless.

The rules Lunar follows, all from A1111:

* a batch of N uses ``seed``, ``seed+1``, ... one per image;
* ``-1`` means "pick one", and the picked value is what goes into infotext;
* the **variation seed** (subseed) generates a second noise tensor and the two
  are spherically interpolated by the subseed strength, so strength 0 is the
  original image and 1 is the variation;
* **resize seed from WxH** generates noise at the old size and crops/pads the
  centre into the new one, which is how you keep a composition you liked when
  changing aspect ratio;
* the **RNG source** decides whether the noise comes from the CPU generator or
  the GPU one. They produce different numbers, so an image made with one does
  not reproduce under the other.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from ..core.log import get_logger

log = get_logger(__name__)

RNG_SOURCES = ("gpu", "cpu", "nv")
MAX_SEED = 2**32 - 1


@dataclass
class SeedSpec:
    """Everything that decides what noise a job starts from."""

    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    seed_resize_from_w: int = 0
    seed_resize_from_h: int = 0

    def resolved(self) -> "SeedSpec":
        """A copy with every ``-1`` replaced by a real number."""
        seed = self.seed if self.seed >= 0 else random.randint(0, MAX_SEED)
        subseed = self.subseed if self.subseed >= 0 else random.randint(0, MAX_SEED)
        return SeedSpec(
            seed=int(seed),
            subseed=int(subseed),
            subseed_strength=float(self.subseed_strength),
            seed_resize_from_w=int(self.seed_resize_from_w),
            seed_resize_from_h=int(self.seed_resize_from_h),
        )


def _generator(seed: int, device: str, rng_source: str):
    import torch

    if rng_source == "gpu" and torch.cuda.is_available():
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return generator


def _randn(shape, seed: int, device: str, dtype, rng_source: str):
    """One noise tensor for one seed.

    ``nv`` is accepted as a name and behaves as ``cpu``: reproducing NVIDIA's
    Philox stream bit-for-bit needs a custom kernel, and silently producing
    *different* noise under a name that promises compatibility would be worse
    than saying so. See README.
    """
    import torch

    source = rng_source if rng_source in RNG_SOURCES else "gpu"
    if source == "nv":
        source = "cpu"
    generator = _generator(seed, device, source)
    target = device if source == "gpu" and torch.cuda.is_available() else "cpu"
    noise = torch.randn(
        shape, generator=generator, device=target, dtype=torch.float32
    )
    return noise.to(device=device, dtype=dtype)


def _slerp(low, high, weight: float):
    """Spherical interpolation, which keeps the noise's norm sane.

    A plain lerp between two gaussian tensors shrinks the magnitude towards
    the middle and visibly washes the image out; slerp does not.
    """
    import torch

    low_flat = low.reshape(low.shape[0], -1)
    high_flat = high.reshape(high.shape[0], -1)

    low_norm = low_flat / torch.norm(low_flat, dim=1, keepdim=True)
    high_norm = high_flat / torch.norm(high_flat, dim=1, keepdim=True)

    dot = (low_norm * high_norm).sum(dim=1).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    # Colinear inputs make sin(omega) zero; fall back to a lerp there.
    colinear = sin_omega.abs() < 1e-6
    result = (
        (torch.sin((1.0 - weight) * omega) / sin_omega).unsqueeze(1) * low_flat
        + (torch.sin(weight * omega) / sin_omega).unsqueeze(1) * high_flat
    )
    if bool(colinear.any()):
        lerped = (1.0 - weight) * low_flat + weight * high_flat
        result = torch.where(colinear.unsqueeze(1), lerped, result)
    return result.reshape(low.shape)


def _resize_noise(noise, target_h: int, target_w: int):
    """Centre-crop or centre-pad *noise* into ``target_h x target_w``."""
    import torch

    _, channels, height, width = noise.shape
    if height == target_h and width == target_w:
        return noise

    out = torch.zeros(
        (noise.shape[0], channels, target_h, target_w),
        dtype=noise.dtype,
        device=noise.device,
    )
    copy_h = min(height, target_h)
    copy_w = min(width, target_w)
    src_y = (height - copy_h) // 2
    src_x = (width - copy_w) // 2
    dst_y = (target_h - copy_h) // 2
    dst_x = (target_w - copy_w) // 2
    out[:, :, dst_y : dst_y + copy_h, dst_x : dst_x + copy_w] = noise[
        :, :, src_y : src_y + copy_h, src_x : src_x + copy_w
    ]
    return out


def make_noise(
    shape,
    spec: SeedSpec,
    rng_source: str = "gpu",
    device: str = "cpu",
    dtype: Any = None,
):
    """The starting noise for a whole batch.

    *shape* is ``(batch, channels, latent_h, latent_w)``. Each image in the
    batch gets ``seed + index``, and the variation seed is applied per image
    with the same offset, matching A1111.
    """
    import torch

    dtype = dtype or torch.float32
    batch, channels, latent_h, latent_w = shape

    source_h, source_w = latent_h, latent_w
    if spec.seed_resize_from_w > 0 and spec.seed_resize_from_h > 0:
        source_h = max(1, spec.seed_resize_from_h // 8)
        source_w = max(1, spec.seed_resize_from_w // 8)

    images = []
    for index in range(batch):
        single = (1, channels, source_h, source_w)
        noise = _randn(single, spec.seed + index, device, dtype, rng_source)

        if spec.subseed_strength > 0:
            variation = _randn(
                single, spec.subseed + index, device, dtype, rng_source
            )
            noise = _slerp(noise, variation, float(spec.subseed_strength))

        images.append(_resize_noise(noise, latent_h, latent_w))

    return torch.cat(images, dim=0)


def batch_seeds(spec: SeedSpec, batch_size: int) -> list[int]:
    return [spec.seed + index for index in range(max(1, batch_size))]


def apply_ensd(spec: SeedSpec, ensd: int) -> SeedSpec:
    """"Eta noise seed delta": an offset A1111 adds before generating noise.

    It exists only because a handful of popular early models were shared with
    a non-zero value set, and their seeds do not reproduce without it.
    """
    if not ensd:
        return spec
    shifted = SeedSpec(**vars(spec))
    shifted.seed = spec.seed + int(ensd)
    shifted.subseed = spec.subseed + int(ensd)
    return shifted
