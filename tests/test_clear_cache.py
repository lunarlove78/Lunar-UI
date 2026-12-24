"""Clearing the cache: what goes, what stays, and who is allowed to ask.

Every root here is a throwaway ``tmp_path``. Nothing in this file may ever be
pointed at the project's own ``outputs``, ``outputs-saved`` or ``tmp``.
"""

import os

import pytest
from fastapi.testclient import TestClient

from lunar.core import paths
from lunar.server import api as api_module
from lunar.server import clear_cache as cc
from lunar.server.app import create_app


def write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def roots(tmp_path):
    outputs = tmp_path / "outputs"
    saved = tmp_path / "outputs-saved"
    scratch = tmp_path / "tmp"
    for folder in (outputs, saved, scratch):
        folder.mkdir()
    return outputs, saved, scratch


def run(roots, dry_run):
    outputs, saved, scratch = roots
    return cc.clear(
        outputs_root=outputs, saved_root=saved, tmp_root=scratch, dry_run=dry_run
    )


# ---------------------------------------------------------------------------
# the walker
# ---------------------------------------------------------------------------
def test_dry_run_counts_and_deletes_nothing(roots):
    outputs, _saved, scratch = roots
    image = write(outputs / "260925" / "t2i-260925-12345.png", "12345")
    junk = write(scratch / "work" / "note.bin", "xy")

    report = run(roots, dry_run=True)

    assert report.images == 1
    assert report.temp_files == 1
    assert report.bytes == 7
    assert image.is_file() and junk.is_file()


def test_every_output_goes_and_the_saved_copy_stays(roots):
    outputs, saved, _scratch = roots
    was_saved = write(outputs / "260925" / "keep.png")
    copy = write(saved / "260925" / "keep.png")
    gone = write(outputs / "260925" / "drop.png")

    report = run(roots, dry_run=False)

    assert report.images == 2
    assert not was_saved.exists() and not gone.exists()
    assert copy.is_file()


def test_an_old_nested_day_folder_is_walked_too(roots):
    """Files written before the layout went date-only are still reached."""
    outputs, saved, _scratch = roots
    gone = write(outputs / "260925" / "text2img" / "drop.png")
    flat = write(outputs / "260925" / "t2i-260925-9.png")

    report = run(roots, dry_run=False)

    assert report.images == 2
    assert not gone.exists() and not flat.exists()


def test_the_sidecar_goes_with_its_image(roots):
    outputs, saved, _scratch = roots
    write(outputs / "drop.png")
    drop_txt = write(outputs / "drop.txt")
    write(saved / "keep.png")
    keep_txt = write(saved / "keep.txt")

    run(roots, dry_run=False)

    assert not drop_txt.exists()
    assert keep_txt.is_file()


def test_only_images_are_read_as_images(roots):
    outputs, _saved, _scratch = roots
    stray = write(outputs / "notes.md")
    for name in ("a.png", "b.JPG", "c.jpeg", "d.webp"):
        write(outputs / name)

    report = run(roots, dry_run=False)

    assert report.images == 4
    assert stray.is_file()


def test_the_scratch_folder_is_emptied(roots):
    _outputs, _saved, scratch = roots
    deep = write(scratch / "a" / "b" / "c.txt")

    report = run(roots, dry_run=False)

    assert report.temp_files == 1
    assert not deep.exists()
    assert scratch.is_dir()


def test_empty_folders_are_pruned_but_the_roots_and_stray_files_stay(roots):
    outputs, _saved, scratch = roots
    write(outputs / "260925" / "drop.png")
    stray = write(outputs / "260924" / "notes.md")
    write(scratch / "work" / "x.bin")

    run(roots, dry_run=False)

    assert outputs.is_dir() and scratch.is_dir()
    assert not (outputs / "260925").exists()
    assert stray.is_file()
    assert not (scratch / "work").exists()


def test_the_saved_pile_and_anything_outside_the_roots_are_untouched(tmp_path, roots):
    outputs, saved, _scratch = roots
    mine = write(saved / "260925" / "mine.png")
    elsewhere = write(tmp_path / "elsewhere" / "photo.png")

    run(roots, dry_run=False)

    assert mine.is_file()
    assert elsewhere.is_file()
    assert saved.is_dir()


def test_an_outputs_root_inside_the_saved_pile_is_refused(tmp_path):
    saved = tmp_path / "outputs-saved"
    outputs = saved / "inner"
    scratch = tmp_path / "tmp"
    for folder in (outputs, scratch):
        folder.mkdir(parents=True)
    image = write(outputs / "a.png")

    report = cc.clear(
        outputs_root=outputs, saved_root=saved, tmp_root=scratch, dry_run=False
    )

    assert report.images == 0
    assert image.is_file()


def test_a_saved_folder_nested_inside_outputs_is_left_alone(tmp_path):
    outputs = tmp_path / "outputs"
    saved = outputs / "outputs-saved"
    scratch = tmp_path / "tmp"
    for folder in (outputs, saved, scratch):
        folder.mkdir(parents=True, exist_ok=True)
    kept = write(outputs / "260925" / "keep.png")
    saved_copy = write(saved / "260925" / "keep.png")
    only_saved = write(saved / "260901" / "old.png")
    saved_sidecar = write(saved / "260901" / "old.txt")
    empty_saved_day = saved / "260801"
    empty_saved_day.mkdir()
    gone = write(outputs / "260925" / "drop.png")

    dry = cc.clear(
        outputs_root=outputs, saved_root=saved, tmp_root=scratch, dry_run=True
    )
    assert dry.images == 2
    assert gone.is_file() and only_saved.is_file()

    report = cc.clear(
        outputs_root=outputs, saved_root=saved, tmp_root=scratch, dry_run=False
    )

    assert report.images == 2
    assert not gone.exists() and not kept.exists()
    assert saved_copy.is_file()
    assert only_saved.is_file() and saved_sidecar.is_file()
    assert empty_saved_day.is_dir()


def test_missing_roots_are_not_an_error(tmp_path):
    report = cc.clear(
        outputs_root=tmp_path / "nope",
        saved_root=tmp_path / "also-nope",
        tmp_root=None,
        dry_run=False,
    )
    assert report.as_dict() == {
        "images": 0,
        "temp_files": 0,
        "bytes": 0,
        "skipped": 0,
    }


def _can_link(tmp_path) -> bool:
    target = tmp_path / "link-probe"
    source = tmp_path / "link-source"
    source.mkdir()
    try:
        target.symlink_to(source, target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    finally:
        if target.exists() or target.is_symlink():
            try:
                target.unlink()
            except OSError:
                pass
        source.rmdir()
    return True


def test_a_link_out_of_the_roots_is_stepped_over(tmp_path, roots):
    if not _can_link(tmp_path):
        pytest.skip("this OS or account cannot create symlinks")

    outputs, _saved, _scratch = roots
    outside = tmp_path / "photos"
    outside.mkdir()
    treasure = write(outside / "wedding.png")
    os.symlink(outside, outputs / "linked", target_is_directory=True)

    report = run(roots, dry_run=False)

    assert treasure.is_file()
    assert report.images == 0
    assert (outputs / "linked").is_symlink()


# ---------------------------------------------------------------------------
# the route
# ---------------------------------------------------------------------------
class _Queue:
    def __init__(self, running=None, pending=()):
        self._snapshot = {"running": running, "pending": list(pending)}

    def snapshot(self):
        return self._snapshot

    # the app's shutdown drains whatever queue it finds
    def clear_pending(self, reason=""):
        return 0

    def stop(self, timeout=0.0):
        return None


@pytest.fixture
def local_client(roots, monkeypatch):
    outputs, saved, scratch = roots
    monkeypatch.setattr(api_module, "_outputs_root", lambda: outputs.resolve())
    monkeypatch.setattr(api_module, "_outputs_saved_root", lambda: saved.resolve())
    monkeypatch.setattr(paths, "TMP_DIR", scratch)
    with TestClient(
        create_app(start_worker=False), client=("127.0.0.1", 50000)
    ) as client:
        yield client


def test_route_dry_run_counts_without_deleting(local_client, roots):
    outputs, _saved, scratch = roots
    image = write(outputs / "a.png", "1234")
    write(scratch / "b.bin", "1")

    body = local_client.post("/api/clear-cache", json={"dry_run": True}).json()

    assert body == {"images": 1, "temp_files": 1, "bytes": 5, "skipped": 0}
    assert image.is_file()


def test_route_with_no_body_at_all_is_a_dry_run(local_client, roots):
    outputs, _saved, _scratch = roots
    image = write(outputs / "a.png")

    response = local_client.post("/api/clear-cache")

    assert response.status_code == 200
    assert response.json()["images"] == 1
    assert image.is_file()


def test_route_deletes_on_the_real_run(local_client, roots):
    outputs, saved, scratch = roots
    write(outputs / "keep.png")
    write(saved / "keep.png")
    gone = write(outputs / "drop.png")
    junk = write(scratch / "junk.bin")

    body = local_client.post("/api/clear-cache", json={"dry_run": False}).json()

    assert body["images"] == 2 and body["temp_files"] == 1
    assert not gone.exists() and not junk.exists()
    assert not (outputs / "keep.png").exists()
    assert (saved / "keep.png").is_file()


def test_route_is_refused_from_another_machine(roots, monkeypatch):
    outputs, saved, scratch = roots
    monkeypatch.setattr(api_module, "_outputs_root", lambda: outputs.resolve())
    monkeypatch.setattr(api_module, "_outputs_saved_root", lambda: saved.resolve())
    monkeypatch.setattr(paths, "TMP_DIR", scratch)
    image = write(outputs / "a.png")

    with TestClient(
        create_app(start_worker=False), client=("10.0.0.9", 50000)
    ) as client:
        response = client.post("/api/clear-cache", json={"dry_run": False})

    assert response.status_code == 403
    assert image.is_file()


@pytest.mark.parametrize(
    "queue", [_Queue(running="abc"), _Queue(pending=["abc"])], ids=["running", "queued"]
)
def test_route_is_refused_while_a_job_is_in_flight(local_client, roots, queue):
    outputs, _saved, _scratch = roots
    image = write(outputs / "a.png")
    local_client.app.state.jobs = queue

    response = local_client.post("/api/clear-cache", json={"dry_run": False})

    assert response.status_code == 409
    assert image.is_file()


def test_route_prunes_the_image_browser_index(roots, monkeypatch, tmp_path):
    from fastapi import FastAPI
    from PIL import Image

    from lunar.browser.scanner import BrowserService
    from lunar.browser.store import BrowserStore

    outputs, saved, scratch = roots
    monkeypatch.setattr(api_module, "_outputs_root", lambda: outputs.resolve())
    monkeypatch.setattr(api_module, "_outputs_saved_root", lambda: saved.resolve())
    monkeypatch.setattr(paths, "TMP_DIR", scratch)
    Image.new("RGB", (8, 8)).save(outputs / "a.png")
    Image.new("RGB", (8, 8)).save(saved / "keep.png")

    service = BrowserService(
        store=BrowserStore(tmp_path / "db" / "index.db"), thumbs_dir=tmp_path / "thumbs"
    )
    try:
        for folder in (outputs, saved):
            service.scan(service.add_root(str(folder))["id"])
        assert service.store.total() == 2
        row = service.store.search(q="a.png")[1][0]
        thumb = service.thumb(service.store.get(row["id"]))
        assert thumb is not None and thumb.is_file()

        app = FastAPI()
        app.include_router(api_module.router)
        app.state.browser = service
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            body = client.post("/api/clear-cache", json={"dry_run": False}).json()
        assert body["images"] == 1

        assert service.store.total() == 1
        assert not thumb.is_file()
    finally:
        service.stop(timeout=2.0)
