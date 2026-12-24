"""img2img's pixel-space helpers: geometry, masks, and the paste back.

None of this needs a GPU, a checkpoint or comfy, which is why it lives in its
own module: the resize modes and the "only masked" crop are where img2img
goes wrong, and they can be pinned down exactly.
"""

import numpy as np
import pytest
from PIL import Image

from lunar.engine import img2img_ops as ops


def solid(width, height, colour=(120, 40, 200)):
    return Image.new("RGB", (width, height), colour)


def mask_with_box(size, box, value=255):
    """A black mask with one white rectangle, ``box`` = (x1, y1, x2, y2)."""
    mask = Image.new("L", size, 0)
    mask.paste(value, box)
    return mask


# ---------------------------------------------------------------------------
# resize modes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", [ops.RESIZE_JUST, ops.RESIZE_CROP, ops.RESIZE_FILL])
def test_every_mode_lands_on_the_exact_target_size(mode):
    out = ops.resize_image(solid(200, 100), 512, 512, mode)
    assert out.size == (512, 512)


def test_just_resize_stretches_and_keeps_no_aspect():
    # A tall red bar on the left half stays on the left half, stretched.
    img = Image.new("RGB", (100, 50), (0, 0, 0))
    img.paste((255, 0, 0), (0, 0, 50, 50))
    out = ops.resize_image(img, 200, 200, ops.RESIZE_JUST)
    array = np.asarray(out)
    assert array[100, 10][0] > 200  # still red on the left
    assert array[100, 190][0] < 50  # still black on the right


def test_crop_and_resize_covers_and_centre_crops():
    # 200x100 into a square: the sides are cropped, the centre survives.
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    img.paste((0, 255, 0), (90, 0, 110, 100))  # a green stripe down the middle
    out = ops.resize_image(img, 100, 100, ops.RESIZE_CROP)
    array = np.asarray(out)
    assert out.size == (100, 100)
    assert array[50, 50][1] > 200  # the middle stripe is still in the middle


def test_resize_and_fill_keeps_the_picture_whole_and_fills_the_bars():
    # A wide image into a square: the content is fitted, bars are edge-filled.
    img = Image.new("RGB", (200, 100), (10, 20, 30))
    img.paste((240, 0, 0), (0, 0, 200, 4))  # a red band along the top edge
    out = ops.resize_image(img, 200, 200, ops.RESIZE_FILL)
    array = np.asarray(out)
    assert out.size == (200, 200)
    # The top bar is filled by stretching the top row, which is red.
    assert array[2, 100][0] > 200
    # The middle is the original body colour, not black padding.
    assert tuple(array[100, 100]) == pytest.approx((10, 20, 30), abs=3)


def test_a_resize_to_the_same_size_is_a_copy_not_the_same_object():
    img = solid(64, 64)
    out = ops.resize_image(img, 64, 64, ops.RESIZE_JUST)
    assert out is not img
    assert np.array_equal(np.asarray(out), np.asarray(img))


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------
def test_prepare_mask_returns_single_channel_at_the_target_size():
    mask = ops.prepare_mask(mask_with_box((100, 50), (10, 10, 40, 40)), 64, 64, 0, 0, False)
    assert mask.mode == "L"
    assert mask.size == (64, 64)


def test_invert_swaps_which_side_is_repainted():
    raw = mask_with_box((64, 64), (0, 0, 32, 64))
    plain = np.asarray(ops.prepare_mask(raw, 64, 64, 0, 0, False))
    flipped = np.asarray(ops.prepare_mask(raw, 64, 64, 0, 0, True))
    assert plain[32, 10] == 255 and plain[32, 50] == 0
    assert flipped[32, 10] == 0 and flipped[32, 50] == 255


def test_blur_softens_the_edge_without_moving_the_middle():
    raw = mask_with_box((64, 64), (16, 16, 48, 48))
    sharp = np.asarray(ops.prepare_mask(raw, 64, 64, 0, 0, False)).astype(int)
    soft = np.asarray(ops.prepare_mask(raw, 64, 64, 0, 4, False)).astype(int)
    assert soft[32, 32] == 255  # the centre is still fully masked
    edge = soft[32, 14:18]
    assert 0 < edge.max() < 255  # something between black and white appeared
    assert not np.array_equal(soft, sharp)


def test_no_blur_leaves_the_mask_binary():
    raw = mask_with_box((64, 64), (16, 16, 48, 48))
    values = set(np.unique(np.asarray(ops.prepare_mask(raw, 64, 64, 0, 0, False))))
    assert values <= {0, 255}


# ---------------------------------------------------------------------------
# the "only masked" crop region
# ---------------------------------------------------------------------------
def test_an_empty_mask_has_no_crop_region():
    assert ops.masked_bbox(Image.new("L", (128, 128), 0), 32, 512, 512) is None


def test_the_region_covers_the_mask_and_its_padding():
    mask = mask_with_box((256, 256), (100, 100, 140, 140))
    x1, y1, x2, y2 = ops.masked_bbox(mask, 10, 512, 512)
    assert x1 <= 90 and y1 <= 90
    assert x2 >= 150 and y2 >= 150


def test_the_region_is_clamped_to_the_image():
    mask = mask_with_box((128, 128), (0, 0, 20, 20))
    x1, y1, x2, y2 = ops.masked_bbox(mask, 64, 512, 512)
    assert (x1, y1) == (0, 0)
    assert x2 <= 128 and y2 <= 128


def test_the_region_is_expanded_to_the_target_aspect_ratio():
    # A square mask, generated at 2:1, has to grow sideways.
    mask = mask_with_box((512, 512), (200, 200, 260, 260))
    x1, y1, x2, y2 = ops.masked_bbox(mask, 0, 1024, 512)
    ratio = (x2 - x1) / (y2 - y1)
    assert ratio == pytest.approx(2.0, abs=0.1)


def test_a_tall_target_grows_the_region_downwards_not_sideways():
    mask = mask_with_box((512, 512), (200, 200, 300, 240))
    x1, y1, x2, y2 = ops.masked_bbox(mask, 0, 512, 1024)
    ratio = (x2 - x1) / (y2 - y1)
    assert ratio == pytest.approx(0.5, abs=0.1)


# ---------------------------------------------------------------------------
# putting it back
# ---------------------------------------------------------------------------
def test_composite_leaves_every_unmasked_pixel_byte_identical():
    original = Image.new("RGB", (64, 64), (10, 20, 30))
    generated = Image.new("RGB", (64, 64), (200, 100, 50))
    mask = mask_with_box((64, 64), (16, 16, 48, 48))

    out = np.asarray(ops.composite(original, generated, mask))
    source = np.asarray(original)

    outside = np.ones((64, 64), bool)
    outside[16:48, 16:48] = False
    assert np.array_equal(out[outside], source[outside])
    assert tuple(out[32, 32]) == (200, 100, 50)


def test_composite_resizes_a_generated_image_that_does_not_match():
    original = Image.new("RGB", (64, 64), (10, 20, 30))
    generated = Image.new("RGB", (32, 32), (200, 100, 50))
    out = ops.composite(original, generated, mask_with_box((64, 64), (0, 0, 64, 64)))
    assert out.size == (64, 64)


# ---------------------------------------------------------------------------
# masked content: fill
# ---------------------------------------------------------------------------
def test_fill_masked_replaces_the_hole_with_the_surrounding_colour():
    img = Image.new("RGB", (64, 64), (0, 160, 0))
    img.paste((255, 0, 0), (24, 24, 40, 40))  # the bit we are about to erase
    mask = mask_with_box((64, 64), (24, 24, 40, 40))

    out = np.asarray(ops.fill_masked(img, mask))
    centre = out[32, 32]
    assert centre[0] < 120  # the red is gone
    assert centre[1] > 100  # replaced by the green around it


def test_fill_masked_leaves_the_unmasked_pixels_alone():
    img = Image.new("RGB", (64, 64), (0, 160, 0))
    img.paste((255, 0, 0), (24, 24, 40, 40))
    mask = mask_with_box((64, 64), (24, 24, 40, 40))

    out = np.asarray(ops.fill_masked(img, mask))
    source = np.asarray(img)
    outside = np.ones((64, 64), bool)
    outside[24:40, 24:40] = False
    assert np.array_equal(out[outside], source[outside])


def test_describe_fill_names_the_four_options():
    assert [ops.describe_fill(i) for i in range(4)] == [
        "fill",
        "original",
        "latent noise",
        "latent nothing",
    ]
    assert ops.describe_fill(99) == "original"
