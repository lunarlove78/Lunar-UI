"""Pixel-space helpers for img2img and inpainting.

Everything here is PIL and numpy: no torch, no comfy, no GPU. That is
deliberate -- the geometry (which resize mode, which crop region, how the
result is pasted back) is where img2img actually goes wrong, and it can all
be tested on a laptop with no card in it.

The conventions are A1111's, because the parameters come from its UI and land
in its infotext:

* a mask is a single-channel image that is **white where the image gets
  repainted**,
* ``resize_mode`` is 0 "just resize", 1 "crop and resize", 2 "resize and
  fill",
* "only masked" inpainting crops a padded region around the mask, expands it
  to the target aspect ratio, generates at the target size, and pastes the
  result back through the same mask.
"""

from __future__ import annotations

from typing import Any

#: resize_mode values, as the UI numbers them
RESIZE_JUST = 0
RESIZE_CROP = 1
RESIZE_FILL = 2

#: inpainting_fill values ("masked content")
FILL_FILL = 0
FILL_ORIGINAL = 1
FILL_LATENT_NOISE = 2
FILL_LATENT_NOTHING = 3

#: what each fill value is called in infotext
FILL_NAMES = ("fill", "original", "latent noise", "latent nothing")


def _lanczos():
    from PIL import Image

    return Image.LANCZOS


# ---------------------------------------------------------------------------
# resizing
# ---------------------------------------------------------------------------
def resize_image(img, width: int, height: int, mode: int = RESIZE_JUST):
    """Resize *img* to exactly ``width x height`` the way A1111 does.

    * ``0`` stretches to fit, ignoring the aspect ratio,
    * ``1`` scales to cover and centre-crops the overflow,
    * ``2`` scales to fit and fills the two bars by extending the edge rows
      or columns of the scaled image.
    """
    from PIL import Image

    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if img.width == width and img.height == height:
        return img.copy()

    mode = int(mode)
    if mode == RESIZE_CROP:
        scale = max(width / img.width, height / img.height)
        inner_w = max(1, int(round(img.width * scale)))
        inner_h = max(1, int(round(img.height * scale)))
        scaled = img.resize((inner_w, inner_h), _lanczos())
        left = (inner_w - width) // 2
        top = (inner_h - height) // 2
        return scaled.crop((left, top, left + width, top + height))

    if mode == RESIZE_FILL:
        scale = min(width / img.width, height / img.height)
        inner_w = max(1, min(width, int(round(img.width * scale))))
        inner_h = max(1, min(height, int(round(img.height * scale))))
        scaled = img.resize((inner_w, inner_h), _lanczos())
        out = Image.new(img.mode, (width, height))
        left = (width - inner_w) // 2
        top = (height - inner_h) // 2
        out.paste(scaled, (left, top))
        _extend_edges(out, scaled, left, top)
        return out

    return img.resize((width, height), _lanczos())


def _extend_edges(out, scaled, left: int, top: int) -> None:
    """Fill the bars around a fitted paste by stretching its edge pixels."""
    width, height = out.size
    right = left + scaled.width
    bottom = top + scaled.height

    if top > 0:
        strip = scaled.crop((0, 0, scaled.width, 1)).resize(
            (scaled.width, top), _lanczos()
        )
        out.paste(strip, (left, 0))
    if bottom < height:
        strip = scaled.crop((0, scaled.height - 1, scaled.width, scaled.height))
        strip = strip.resize((scaled.width, height - bottom), _lanczos())
        out.paste(strip, (left, bottom))
    if left > 0:
        strip = out.crop((left, 0, left + 1, height)).resize((left, height), _lanczos())
        out.paste(strip, (0, 0))
    if right < width:
        strip = out.crop((right - 1, 0, right, height))
        strip = strip.resize((width - right, height), _lanczos())
        out.paste(strip, (right, 0))


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------
def prepare_mask(
    mask_img,
    width: int,
    height: int,
    mode: int = RESIZE_JUST,
    blur: int = 0,
    invert: bool = False,
):
    """A mask as the sampler wants it: single channel, white = repaint.

    Inverted first (the "inpaint not masked" switch flips which side is
    repainted), then resized with the same resize mode as the image, then
    blurred -- blurring last keeps the soft edge the same width whatever the
    input resolution was.
    """
    from PIL import ImageFilter, ImageOps

    mask = mask_img.convert("L")
    if invert:
        mask = ImageOps.invert(mask)
    mask = resize_image(mask, width, height, mode)
    if blur and int(blur) > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(int(blur)))
    return mask


def masked_bbox(
    mask, padding: int, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """The region "only masked" generates, or ``None`` for an empty mask.

    The white pixels' bounding box, grown by *padding*, then grown again
    until it matches the ``width x height`` aspect ratio, and clamped to the
    mask's own size throughout. This is A1111's ``get_crop_region`` followed
    by ``expand_crop_region``.
    """
    import numpy as np

    array = np.array(mask.convert("L"))
    rows = np.any(array > 0, axis=1)
    cols = np.any(array > 0, axis=0)
    if not rows.any() or not cols.any():
        return None

    image_h, image_w = array.shape[:2]
    padding = max(0, int(padding))
    y_indices = np.where(rows)[0]
    x_indices = np.where(cols)[0]

    x1 = max(int(x_indices[0]) - padding, 0)
    y1 = max(int(y_indices[0]) - padding, 0)
    x2 = min(int(x_indices[-1]) + 1 + padding, image_w)
    y2 = min(int(y_indices[-1]) + 1 + padding, image_h)

    return _expand_to_ratio((x1, y1, x2, y2), int(width), int(height), image_w, image_h)


def _expand_to_ratio(
    region: tuple[int, int, int, int],
    width: int,
    height: int,
    image_w: int,
    image_h: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = region
    if width <= 0 or height <= 0:
        return x1, y1, x2, y2

    ratio_region = (x2 - x1) / max(1, (y2 - y1))
    ratio_target = width / height

    if ratio_region > ratio_target:
        desired = (x2 - x1) / ratio_target
        diff = int(desired - (y2 - y1))
        if diff > 0:
            y1 -= diff // 2
            y2 += diff - diff // 2
            if y2 >= image_h:
                over = y2 - image_h
                y2 -= over
                y1 -= over
            if y1 < 0:
                y2 -= y1
                y1 = 0
            y2 = min(y2, image_h)
    else:
        desired = (y2 - y1) * ratio_target
        diff = int(desired - (x2 - x1))
        if diff > 0:
            x1 -= diff // 2
            x2 += diff - diff // 2
            if x2 >= image_w:
                over = x2 - image_w
                x2 -= over
                x1 -= over
            if x1 < 0:
                x2 -= x1
                x1 = 0
            x2 = min(x2, image_w)

    return int(x1), int(y1), int(x2), int(y2)


# ---------------------------------------------------------------------------
# putting the result back
# ---------------------------------------------------------------------------
def composite(original, generated, mask_blurred):
    """Paste *generated* over *original* through *mask_blurred*.

    Where the mask is black the result is byte-for-byte the original, which
    is the whole point of inpainting: the rest of the picture must not drift
    through a VAE round trip.
    """
    from PIL import Image

    base = original.convert("RGB")
    top = generated.convert("RGB")
    if top.size != base.size:
        top = top.resize(base.size, _lanczos())
    mask = mask_blurred.convert("L")
    if mask.size != base.size:
        mask = mask.resize(base.size, _lanczos())
    return Image.composite(top, base, mask)


def fill_masked(img, mask):
    """"Masked content: fill" -- the masked area gets the colour around it.

    A1111's trick: composite the image onto itself at falling blur radii with
    the masked pixels held at zero alpha, so colour bleeds inwards from the
    surroundings, and finish with an unblurred pass so everything outside the
    mask is restored exactly.
    """
    from PIL import Image, ImageFilter, ImageOps

    base = img.convert("RGB")
    mask = mask.convert("L")
    if mask.size != base.size:
        mask = mask.resize(base.size, _lanczos())

    out = Image.new("RGBA", base.size)
    holed = Image.new("RGBa", base.size)
    holed.paste(base.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(mask))

    for radius, repeats in ((256, 1), (64, 1), (16, 2), (4, 4), (2, 2), (0, 1)):
        blurred = holed.filter(ImageFilter.GaussianBlur(radius)).convert("RGBA")
        for _ in range(repeats):
            out.alpha_composite(blurred)

    return out.convert("RGB")


def describe_fill(value: Any) -> str:
    """``1`` -> ``"original"``, for infotext."""
    try:
        index = int(value)
    except (TypeError, ValueError):
        return FILL_NAMES[FILL_ORIGINAL]
    if 0 <= index < len(FILL_NAMES):
        return FILL_NAMES[index]
    return FILL_NAMES[FILL_ORIGINAL]
