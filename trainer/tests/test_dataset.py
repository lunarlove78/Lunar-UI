"""One dataset folder resolved into sd-scripts subsets, and its numbers."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import dataset as D


def _png(path: Path, w: int, h: int) -> None:
    from PIL import Image

    Image.new("RGB", (w, h), (90, 70, 60)).save(path)


def _set(folder: Path, sizes: list[tuple[int, int]], captions: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i, (w, h) in enumerate(sizes):
        _png(folder / f"img{i:02d}.png", w, h)
        if i < captions:
            (folder / f"img{i:02d}.txt").write_text("a photo", encoding="utf-8")
    return folder


@pytest.fixture(autouse=True)
def _fresh_cache():
    D.clear_cache()
    yield
    D.clear_cache()


# ---------------------------------------------------------------- resolve


def test_loose_images_make_one_subset(tmp_path):
    d = _set(tmp_path / "flat", [(512, 512)] * 3, 3)
    got = D.resolve_dataset(d, 5)
    assert got.errors == []
    assert len(got.subsets) == 1
    assert Path(got.subsets[0].image_dir) == d
    assert got.subsets[0].num_repeats == 5
    assert got.subsets[0].from_prefix is False


def test_prefixed_subfolders_take_their_own_repeats(tmp_path):
    root = tmp_path / "tree"
    _set(root / "3_wolf", [(512, 512)] * 2, 2)
    _set(root / "10_pony", [(512, 512)], 1)
    _set(root / "plain", [(512, 512)] * 4, 0)
    got = D.resolve_dataset(root, 7)
    assert got.errors == []
    by_name = {s.name: s for s in got.subsets}
    assert by_name["3_wolf"].num_repeats == 3
    assert by_name["3_wolf"].from_prefix is True
    assert by_name["10_pony"].num_repeats == 10
    assert by_name["plain"].num_repeats == 7
    assert by_name["plain"].from_prefix is False


def test_the_form_repeats_only_move_the_unprefixed_row(tmp_path):
    root = tmp_path / "tree"
    _set(root / "3_wolf", [(512, 512)], 1)
    _set(root / "plain", [(512, 512)], 1)
    before = {s.name: s.num_repeats for s in D.resolve_dataset(root, 2).subsets}
    after = {s.name: s.num_repeats for s in D.resolve_dataset(root, 9).subsets}
    assert before["3_wolf"] == after["3_wolf"] == 3
    assert before["plain"] == 2
    assert after["plain"] == 9


def test_subfolders_with_no_images_are_skipped_with_a_note(tmp_path):
    root = tmp_path / "tree"
    _set(root / "2_good", [(512, 512)], 1)
    (root / "empty").mkdir()
    (root / "docs").mkdir()
    (root / "docs" / "readme.md").write_text("x", encoding="utf-8")
    got = D.resolve_dataset(root, 1)
    assert [s.name for s in got.subsets] == ["2_good"]
    assert any("no images" in n for n in got.notes)


def test_loose_images_and_subfolders_both_train(tmp_path):
    root = tmp_path / "mixed"
    _set(root, [(512, 512)] * 2, 2)
    _set(root / "4_extra", [(512, 512)], 1)
    got = D.resolve_dataset(root, 3)
    assert got.errors == []
    assert [s.name for s in got.subsets] == [root.name, "4_extra"]
    assert got.subsets[0].num_repeats == 3
    assert got.subsets[1].num_repeats == 4
    assert any("loose images" in n for n in got.notes)


def test_never_recurses_past_one_level(tmp_path):
    root = tmp_path / "deep"
    _set(root / "a" / "b", [(512, 512)], 1)
    got = D.resolve_dataset(root, 1)
    # "a" holds no images of its own, so nothing is found.
    assert got.subsets == []
    assert got.errors


@pytest.mark.parametrize("value", ["", None, "   "])
def test_an_empty_field_is_an_error(value):
    got = D.resolve_dataset(value, 1)
    assert got.errors == ["dataset_dir is required."]


def test_a_missing_folder_is_an_error(tmp_path):
    got = D.resolve_dataset(tmp_path / "nope", 1)
    assert any("is not a folder" in e for e in got.errors)


def test_an_empty_folder_is_an_error_naming_the_field(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    got = D.resolve_dataset(d, 1)
    assert len(got.errors) == 1
    assert got.errors[0].startswith("dataset_dir:")
    assert "none one level down" in got.errors[0]


def test_only_the_extensions_sd_scripts_accepts_count(tmp_path):
    d = tmp_path / "exts"
    d.mkdir()
    _png(d / "a.png", 64, 64)
    (d / "b.tiff").write_bytes(b"\x00")
    (d / "c.txt").write_text("x", encoding="utf-8")
    got = D.resolve_dataset(d, 1)
    assert len(got.subsets) == 1
    stats = D.dataset_stats({"dataset_dir": str(d)})
    assert stats["total"]["images"] == 1


def test_a_reg_folder_is_resolved_the_same_way_and_marked(tmp_path):
    train = _set(tmp_path / "train", [(512, 512)], 1)
    reg = tmp_path / "reg"
    _set(reg / "2_class", [(512, 512)] * 2, 0)
    got = D.resolve_all({
        "dataset_dir": str(train), "num_repeats": 1, "reg_dataset_dir": str(reg),
    })
    assert got.errors == []
    assert [s.is_reg for s in got.subsets] == [False, True]
    assert got.subsets[1].num_repeats == 2


def test_a_bad_reg_folder_names_its_own_field(tmp_path):
    train = _set(tmp_path / "train", [(512, 512)], 1)
    got = D.resolve_all({
        "dataset_dir": str(train), "reg_dataset_dir": str(tmp_path / "gone"),
    })
    assert any(e.startswith("reg_dataset_dir") for e in got.errors)


# ---------------------------------------------------------------- stats


def test_sizes_counts_and_steps(tmp_path):
    d = _set(tmp_path / "set", [(512, 512), (1024, 1024), (768, 512)], 2)
    res = D.dataset_stats({
        "dataset_dir": str(d), "num_repeats": 2,
        "batch_size": 4, "max_train_epochs": 3,
    })
    row = res["rows"][0]
    assert row["images"] == 3
    assert row["captions"] == 2
    assert row["missing_captions"] == 1
    assert row["effective"] == 6
    assert row["max"] == [1024, 1024]      # largest by pixel area
    assert row["min"] == [512, 512]        # 262144 < 393216
    assert row["avg"] == [768, 683]        # (512+1024+768)/3, (512+1024+512)/3
    assert res["total"]["images"] == 3
    assert res["steps_per_epoch"] == 2     # ceil(6 / 4)
    assert res["total_steps"] == 6
    assert res["total_steps_bs1"] == 18    # 6 effective x 3 epochs
    assert res["epochs"] == 3


def test_totals_sum_across_subsets(tmp_path):
    root = tmp_path / "tree"
    _set(root / "3_a", [(512, 512)] * 2, 2)
    _set(root / "b", [(1024, 1024)] * 3, 0)
    res = D.dataset_stats({
        "dataset_dir": str(root), "num_repeats": 1, "batch_size": 1,
    })
    assert [r["name"] for r in res["rows"]] == ["3_a", "b"]
    assert res["total"]["images"] == 5
    assert res["total"]["captions"] == 2
    assert res["total"]["missing_captions"] == 3
    assert res["total"]["effective"] == 2 * 3 + 3 * 1
    assert res["steps_per_epoch"] == 9
    assert res["total_steps"] is None      # no epochs given
    assert res["total_steps_bs1"] is None


def test_caption_extension_is_honoured(tmp_path):
    d = tmp_path / "set"
    d.mkdir()
    _png(d / "a.png", 64, 64)
    (d / "a.caption").write_text("x", encoding="utf-8")
    assert D.dataset_stats({"dataset_dir": str(d)})["total"]["captions"] == 0
    res = D.dataset_stats({"dataset_dir": str(d), "caption_extension": "caption"})
    assert res["caption_extension"] == ".caption"
    assert res["total"]["captions"] == 1


def test_the_folder_scan_is_cached_on_mtime_and_count(tmp_path):
    d = _set(tmp_path / "set", [(512, 512)], 1)
    first = D.dataset_stats({"dataset_dir": str(d)})
    assert first["total"]["images"] == 1
    calls = []
    real = D._image_size
    D._image_size = lambda p: (calls.append(p), real(p))[1]
    try:
        again = D.dataset_stats({"dataset_dir": str(d)})
        assert again["total"]["images"] == 1
        assert calls == []                 # served from the cache
        _png(d / "second.png", 64, 64)
        third = D.dataset_stats({"dataset_dir": str(d)})
        assert third["total"]["images"] == 2
        assert calls                       # the folder changed, so it rescanned
    finally:
        D._image_size = real


def test_buckets_are_only_computed_when_asked(tmp_path):
    d = _set(tmp_path / "set", [(1024, 1024)], 1)
    assert "buckets" not in D.dataset_stats({"dataset_dir": str(d)})
    res = D.dataset_stats({"dataset_dir": str(d), "resolution": "1024"},
                          buckets=True)
    assert res["buckets"] == [{"w": 1024, "h": 1024, "count": 1}]


def test_stats_on_a_bad_folder_report_the_error_and_nothing_else(tmp_path):
    res = D.dataset_stats({"dataset_dir": str(tmp_path / "gone")})
    assert res["errors"]
    assert res["rows"] == []
    assert res["total"]["images"] == 0
    assert res["steps_per_epoch"] == 0
