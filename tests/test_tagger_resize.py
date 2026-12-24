"""The dataset resize: the size arithmetic, the dry run and the run itself.

No model and no worker: an upscaler is a callable the job is handed, and here
it is a stand-in that records what it was asked for.
"""

import threading

import pytest
from PIL import Image

from lunar.core import resize_presets
from lunar.tagger import imageops, resize
from lunar.tagger.resize import ResizeConfig, plan_size


# ---------------------------------------------------------------------------
# the arithmetic
# ---------------------------------------------------------------------------
def test_an_image_inside_the_window_on_the_grid_is_left_alone():
    one = plan_size(1280, 1024, 1024, 1536, 64)
    assert (one.width, one.height) == (1280, 1024)
    assert one.unchanged and not one.grows


def test_a_large_image_comes_down_to_the_maximum():
    one = plan_size(3000, 2000, 1024, 1536, 64)
    assert (one.width, one.height) == (1536, 1024)
    assert not one.grows and one.trimmed == 0.0


def test_a_small_image_grows_until_the_short_side_reaches_the_minimum():
    one = plan_size(800, 600, 1024, 1536, 64)
    assert one.grows and one.height == 1024
    assert one.width % 64 == 0 and one.width <= 1536
    # the least trimming of the two buckets either side
    assert one.width == 1344 and one.trimmed < 0.02


def test_the_maximum_wins_over_the_minimum_on_a_long_image():
    one = plan_size(4000, 1000, 1024, 1536, 64)
    assert one.width == 1536 and one.height < 1024


def test_a_long_small_image_stops_growing_at_the_maximum():
    one = plan_size(1000, 250, 1024, 1536, 64)
    assert one.width == 1536 and one.grows


@pytest.mark.parametrize("bucket", [1, 16, 64, 128])
def test_fill_max_brings_every_long_side_to_the_maximum(bucket):
    sizes = [(800, 800), (1200, 1100), (1100, 1200), (600, 900), (3000, 2000), (1000, 250),
             (1280, 1024), (1531, 1021), (997, 613), (1537, 1536)]
    for width, height in sizes:
        one = plan_size(width, height, 1024, 1536, bucket, fill_max=True)
        assert max(one.width, one.height) == 1536, (width, height)
        assert (one.width >= one.height) == (width >= height) or one.width == one.height
        assert one.width % bucket == 0 and one.height % bucket == 0


def test_fill_max_ignores_the_minimum_and_stays_under_an_uneven_maximum():
    assert plan_size(900, 700, 64, 1536, 64, True) == plan_size(900, 700, 1536, 1536, 64, True)
    assert plan_size(800, 800, 1024, 1500, 64, True).width == 1472


def test_portrait_and_landscape_mirror_each_other():
    wide = plan_size(1700, 1100, 1024, 1536, 128)
    tall = plan_size(1100, 1700, 1024, 1536, 128)
    assert (wide.width, wide.height) == (tall.height, tall.width)


def test_both_sides_land_on_the_bucket_and_under_the_maximum():
    for width, height in [(1023, 777), (640, 480), (5000, 3333), (999, 2001), (1537, 1537)]:
        for bucket in (16, 64, 128):
            one = plan_size(width, height, 1024, 1536, bucket)
            assert one.width % bucket == 0 and one.height % bucket == 0
            assert max(one.width, one.height) <= 1536
            left, top, right, bottom = one.crop
            assert (right - left, bottom - top) == (one.width, one.height)
            assert right <= one.cover_width and bottom <= one.cover_height
            assert 0.0 <= one.trimmed < 0.13


def test_the_trim_is_never_a_stretch():
    one = plan_size(1000, 700, 1024, 1536, 128)
    # the cover size keeps the picture's own shape
    assert abs(one.cover_width / one.cover_height - 1000 / 700) < 0.01


def test_a_bucket_of_one_only_scales():
    one = plan_size(801, 601, 1024, 1536, 1)
    assert one.height == 1024 and one.trimmed == 0.0
    assert one.crop == (0, 0, one.width, one.height)


def test_a_minimum_above_the_maximum_is_read_as_the_maximum():
    one = plan_size(500, 500, 2048, 1024, 64)
    assert (one.width, one.height) == (1024, 1024)


# ---------------------------------------------------------------------------
# a folder
# ---------------------------------------------------------------------------
def picture(path, size, mode="RGB", colour=(40, 90, 160)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, colour).save(path)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "set"
    picture(root / "1_x" / "small.png", (400, 300))
    picture(root / "1_x" / "big.jpg", (3000, 2000))
    picture(root / "1_x" / "fits.png", (1280, 1024))
    picture(root / "2_y" / "square.webp", (640, 640))
    picture(root / "plain" / "other.png", (300, 300))
    picture(root / "loose.png", (300, 300))
    (root / "1_x" / "small.txt").write_text("a, b", encoding="utf-8")
    return root


def config(root, **more):
    return ResizeConfig(input_dir=str(root), **more)


def size(path):
    with Image.open(path) as image:
        return image.size


def snapshot(root):
    return {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_the_plan_counts_without_writing(dataset):
    before = snapshot(dataset)
    out = resize.plan(config(dataset))
    assert out["count"] == 4
    assert (out["upscaled"], out["downscaled"], out["unchanged"]) == (2, 1, 1)
    assert (out["converted"], out["clashing"]) == (0, 0)
    assert {(item["width"], item["height"]) for item in out["sizes"]} >= {(1536, 1024)}
    assert snapshot(dataset) == before


def test_the_plan_and_the_run_agree_on_fill_max(dataset):
    chosen = config(dataset, min_side=64, max_side=256, bucket=64, fill_max=True)
    found = resize.plan(chosen)
    assert found["under_min"] == 0
    assert all(max(one["width"], one["height"]) == 256 for one in found["sizes"])
    assert resize.run(chosen)["written"] == 4
    for name in ("1_x/small.png", "1_x/big.jpg", "1_x/fits.png", "2_y/square.webp"):
        assert max(size(dataset / name)) == 256


def test_the_run_overwrites_the_originals_and_nothing_else(dataset):
    asked = []

    def upscale(image, width, height):
        asked.append((image.size, (width, height)))
        return image.resize((width, height))

    before = snapshot(dataset)
    result = resize.run(config(dataset), upscale=upscale)
    assert result["status"] == "completed"
    assert (result["written"], result["skipped"], result["failed"], result["upscaled"]) == (3, 1, 0, 2)
    assert size(dataset / "1_x" / "small.png") == (1344, 1024)
    assert size(dataset / "1_x" / "big.jpg") == (1536, 1024)
    assert size(dataset / "2_y" / "square.webp") == (1024, 1024)
    # only the two that had to grow went to the upscaler
    assert sorted(was for was, _ in asked) == [(400, 300), (640, 640)]
    # same files as before, each still in its own format
    after = snapshot(dataset)
    assert set(after) == set(before)
    with Image.open(dataset / "1_x" / "big.jpg") as made:
        assert made.format == "JPEG"
    for name in ("1_x/fits.png", "1_x/small.txt", "plain/other.png", "loose.png"):
        assert after[str(dataset / name)] == before[str(dataset / name)]


@pytest.mark.parametrize("more", [
    {}, {"bucket": 1}, {"max_side": 1500}, {"fill_max": True}, {"fill_max": True, "max_side": 1500},
    {"format": "jpg"},
])
def test_a_second_run_changes_nothing(dataset, more):
    resize.run(config(dataset, **more))
    before = snapshot(dataset)
    again = resize.run(config(dataset, **more))
    assert (again["written"], again["skipped"]) == (0, 4)
    assert snapshot(dataset) == before


def test_changing_format_replaces_the_file(dataset):
    picture(dataset / "1_x" / "clear.png", (1024, 1024), "RGBA", (0, 0, 0, 0))
    found = resize.plan(config(dataset, format="jpg"))
    assert (found["converted"], found["transparent"]) == (4, 1)
    resize.run(config(dataset, format="jpg"))
    names = sorted(p.name for p in (dataset / "1_x").iterdir())
    assert names == ["big.jpg", "clear.jpg", "fits.jpg", "small.jpg", "small.txt"]
    with Image.open(dataset / "1_x" / "clear.jpg") as made:
        assert made.format == "JPEG"
        assert made.getpixel((10, 10))[0] > 240  # laid over white, not black


def test_two_images_that_would_share_a_name_are_both_left_alone(dataset):
    picture(dataset / "1_x" / "small.jpg", (500, 500))
    before = snapshot(dataset)
    chosen = config(dataset, format="png")
    assert resize.plan(chosen)["clashing"] == 2
    result = resize.run(chosen)
    assert result["failed"] == 2
    assert {item["file"] for item in result["errors"]} == {"1_x/small.png", "1_x/small.jpg"}
    after = snapshot(dataset)
    for name in ("small.png", "small.jpg"):
        path = str(dataset / "1_x" / name)
        assert after[path] == before[path]
    # keeping each format, they never meet
    assert resize.plan(config(dataset))["clashing"] == 0


def test_an_animation_is_left_alone(dataset):
    path = dataset / "1_x" / "move.gif"
    frames = [Image.new("RGB", (90, 90), colour) for colour in ("red", "blue")]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    before = path.read_bytes()
    assert resize.plan(config(dataset))["animated"] == 1
    assert resize.run(config(dataset))["failed"] == 1
    assert path.read_bytes() == before


def test_an_image_changed_during_its_resize_is_not_overwritten(dataset):
    path = dataset / "2_y" / "square.webp"

    def upscale(image, width, height):
        if image.size == (640, 640):
            path.unlink()
        return image.resize((width, height))

    result = resize.run(config(dataset), upscale=upscale)
    assert result["failed"] == 1 and not path.exists()


def test_a_failed_save_leaves_the_original(dataset, monkeypatch):
    before = snapshot(dataset)

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", boom)
    assert resize.run(config(dataset))["failed"] == 3
    assert snapshot(dataset) == before


def test_resizing_ends_the_image_edit_undo_and_drops_the_training_cache(dataset):
    imageops.delete(dataset.resolve(), ["1_x/fits.png"])
    cache = dataset / "1_x" / "small_0400x0300_sdxl.npz"
    cache.write_bytes(b"x")
    resize.run(config(dataset))
    assert imageops.undo_action(dataset) is None and not cache.exists()


def test_an_unreadable_file_is_one_failure_not_the_end(dataset):
    (dataset / "1_x" / "broken.png").write_bytes(b"not a png")
    assert resize.plan(config(dataset))["unreadable"] == 1
    result = resize.run(config(dataset))
    assert result["failed"] == 1 and result["written"] == 3
    assert result["errors"][0]["file"] == "1_x/broken.png"


def test_an_interrupt_stops_between_images(dataset):
    flag = threading.Event()
    flag.set()
    before = snapshot(dataset)
    result = resize.run(config(dataset), interrupt=flag)
    assert result["status"] == "interrupted" and snapshot(dataset) == before


def test_progress_is_reported(dataset):
    events = []
    resize.run(config(dataset), emit=events.append)
    kinds = [event["type"] for event in events]
    assert kinds[0] == "job_start" and kinds[-1] == "job_end"
    assert sum(1 for kind in kinds if kind == "progress") == 4


# ---------------------------------------------------------------------------
# presets and wiring
# ---------------------------------------------------------------------------
def test_a_preset_never_carries_the_folder():
    snapshot = resize_presets.clean_snapshot(
        {"min_side": 768, "max_side": 1280, "bucket": 128, "input_dir": "C:/x",
         "output_dir": "C:/y", "junk": 1}
    )
    assert snapshot["min_side"] == 768 and snapshot["bucket"] == 128
    assert not {"input_dir", "output_dir", "junk"} & set(snapshot)


def test_a_preset_keeps_fill_max_and_an_old_one_has_it_off():
    assert resize_presets.clean_snapshot({"fill_max": True})["fill_max"] is True
    assert resize_presets.clean_snapshot({"min_side": 768})["fill_max"] is False


def test_a_preset_that_cannot_run_is_refused():
    with pytest.raises(ValueError):
        resize_presets.clean_snapshot({"min_side": 3})
    with pytest.raises(ValueError):
        resize_presets.clean_snapshot({"format": "tga"})


def test_the_worker_knows_the_job():
    from lunar.worker import main as worker_main

    assert "resize_batch" in worker_main.COMMANDS
    assert "resize_batch" in worker_main.JOB_COMMANDS


def test_the_worker_runs_a_lanczos_job_without_the_engine(dataset, monkeypatch):
    from lunar.worker import main as worker_main

    def boom():
        raise AssertionError("a Lanczos run must not boot the engine")

    monkeypatch.setattr(worker_main, "_engine", boom)
    result = worker_main.cmd_resize_batch(
        lambda _event: None, None, config={"input_dir": str(dataset)}
    )
    assert result["written"] == 3
