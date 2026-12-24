"""The Tagger's filesystem layer: what it finds, and how each .txt is written.

Everything runs under tmp_path. Nothing here loads a model, and nothing here
touches models/taggers -- which is deliberately not created until a model is
actually downloaded.
"""

import pytest

from lunar.tagger import files
from lunar.tagger.merge import merge_with_existing
from lunar.tagger.operators import TagOperators
from lunar.tagger.runner import scan


def image(folder, name: str) -> None:
    """A file with an image extension. Nothing here opens it."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"not really an image")


# ---------------------------------------------------------------------------
# input_dir
# ---------------------------------------------------------------------------
def test_input_dir_resolves_an_existing_folder(tmp_path):
    assert files.input_dir(str(tmp_path)) == tmp_path.resolve()


def test_input_dir_strips_the_quotes_a_paste_from_explorer_brings(tmp_path):
    assert files.input_dir(f'"{tmp_path}"') == tmp_path.resolve()


def test_input_dir_rejects_an_empty_path():
    with pytest.raises(files.TaggerPathError):
        files.input_dir("")


def test_input_dir_rejects_a_folder_that_does_not_exist(tmp_path):
    with pytest.raises(files.TaggerPathError):
        files.input_dir(str(tmp_path / "nope"))


def test_input_dir_rejects_a_file(tmp_path):
    target = tmp_path / "a.png"
    target.write_bytes(b"x")
    with pytest.raises(files.TaggerPathError):
        files.input_dir(str(target))



# ---------------------------------------------------------------------------
# the numbered folders
# ---------------------------------------------------------------------------
def test_every_image_extension_is_found(tmp_path):
    for extension in files.IMAGE_EXTENSIONS:
        image(tmp_path / "1_x", f"a{extension}")
    image(tmp_path / "1_x", "B.PNG")
    (tmp_path / "1_x" / "skip.txt").write_text("x", encoding="utf-8")
    image(tmp_path / "1_x", f"{files.TEMP_PREFIX}half.png")
    assert len(files.dataset_images(tmp_path)) == len(files.IMAGE_EXTENSIONS) + 1


def test_only_direct_numbered_folders_with_images_count(tmp_path):
    for name in ("10_b", "3_a", "0_none", "plain", "_runs", "4mychar", "_5_x"):
        image(tmp_path / name, "x.png")
    image(tmp_path / "3_a" / "7_deeper", "y.png")
    image(tmp_path, "loose.png")
    image(tmp_path / ".lunar-undo", "z.png")
    (tmp_path / "2_empty").mkdir()
    found = files.train_folder(tmp_path)
    assert [folder.name for folder, _ in found.subsets] == ["10_b", "3_a"]
    assert len(found.images) == 2
    assert (found.empty, found.loose) == (["2_empty"], 1)
    assert found.unnamed == ["0_none", "4mychar", "_5_x", "_runs", "plain"]
    assert len(found.notes()) == 3


def test_it_is_the_rule_training_uses(tmp_path):
    """The trainer cannot be imported from here, so its pattern is compared."""
    from pathlib import Path

    source = Path(__file__).parents[1] / "trainer" / "app" / "dataset.py"
    assert f'_PREFIX = re.compile(r"{files._NUMBERED.pattern}")' in source.read_text("utf-8")


def test_no_numbered_folder_is_an_error_that_says_what_to_do(tmp_path):
    image(tmp_path / "1_x", "a.png")
    with pytest.raises(files.TaggerPathError, match="folder that holds it"):
        files.dataset_images(tmp_path / "1_x")
    with pytest.raises(files.TaggerPathError, match="1_mychar"):
        files.dataset_images(tmp_path.parent)


def test_the_caption_sits_beside_the_image(tmp_path):
    assert files.caption_path(tmp_path / "a.tagged.png") == tmp_path / "a.tagged.txt"


# ---------------------------------------------------------------------------
# read/write
# ---------------------------------------------------------------------------
def test_write_txt_creates_the_folder_it_needs(tmp_path):
    target = tmp_path / "out" / "nested" / "a.txt"
    files.write_txt(target, "1girl, solo")
    assert target.read_text(encoding="utf-8") == "1girl, solo"


def test_write_txt_replaces_what_was_there(tmp_path):
    target = tmp_path / "a.txt"
    files.write_txt(target, "old")
    files.write_txt(target, "new")
    assert target.read_text(encoding="utf-8") == "new"


def test_read_txt_reads_utf8(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("café, ♀", encoding="utf-8")
    assert files.read_txt(target) == "café, ♀"


def test_read_txt_of_a_missing_file_is_empty(tmp_path):
    assert files.read_txt(tmp_path / "nope.txt") == ""


# ---------------------------------------------------------------------------
# the three existing_txt policies, end to end over the filesystem
# ---------------------------------------------------------------------------
def apply_policy(txt_path, policy: str, new_text: str) -> str:
    """The decision runner.batch makes for one image, in isolation."""
    existing = txt_path.exists()
    if existing and policy == "skip":
        return "skipped"
    text = new_text
    if existing and policy == "merge":
        text = merge_with_existing(files.read_txt(txt_path), text, TagOperators())
    files.write_txt(txt_path, text)
    return "written"


def test_skip_leaves_an_existing_txt_untouched(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("old, tags", encoding="utf-8")
    assert apply_policy(target, "skip", "new") == "skipped"
    assert target.read_text(encoding="utf-8") == "old, tags"


def test_overwrite_replaces_an_existing_txt(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("old, tags", encoding="utf-8")
    assert apply_policy(target, "overwrite", "new, tags") == "written"
    assert target.read_text(encoding="utf-8") == "new, tags"


def test_merge_unions_the_two_tag_lines(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("solo, sfw", encoding="utf-8")
    apply_policy(target, "merge", "1girl, solo")
    assert target.read_text(encoding="utf-8") == "solo, sfw, 1girl"


def test_every_policy_writes_a_file_that_was_not_there(tmp_path):
    for policy in ("skip", "overwrite", "merge"):
        target = tmp_path / f"{policy}.txt"
        assert apply_policy(target, policy, "1girl") == "written"
        assert target.read_text(encoding="utf-8") == "1girl"


# ---------------------------------------------------------------------------
# runner.scan, which is what the route returns
# ---------------------------------------------------------------------------
def test_scan_reports_the_folders_the_counts_and_what_it_skipped(tmp_path):
    image(tmp_path / "1_x", "a.png")
    image(tmp_path / "2_y", "b.png")
    image(tmp_path / "plain", "c.png")
    (tmp_path / "1_x" / "a.txt").write_text("solo", encoding="utf-8")

    result = scan(str(tmp_path))
    assert (result["count"], result["with_txt"]) == (2, 1)
    assert result["folders"] == [{"name": "1_x", "count": 1}, {"name": "2_y", "count": 1}]
    assert result["notes"] == ["Skipped, no repeat number: plain"]
    assert result["sample"] == ["1_x/a.png", "2_y/b.png"]
    assert result["input_dir"] == str(tmp_path.resolve())


def test_scan_samples_at_most_twenty_files(tmp_path):
    for index in range(25):
        image(tmp_path / "1_x", f"{index:03d}.png")
    result = scan(str(tmp_path))
    assert result["count"] == 25
    assert len(result["sample"]) == 20


def test_scan_raises_for_a_folder_that_does_not_exist(tmp_path):
    with pytest.raises(files.TaggerPathError):
        scan(str(tmp_path / "nope"))
