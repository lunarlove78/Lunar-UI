"""The dataset view: every image in a folder, its .txt, and edits to those.

This is the half of the Tagger that needs no model. It lists a folder so the
browser can show each picture beside its tag file, saves one file the user
edited by hand, and applies one edit (remove, replace, prepend, append) across
many files at once.

Like the rest of the Tagger it works in a folder the user names, so every
image is named by its path *relative to that folder* and resolved through
:func:`resolve` before anything is read or written. Pure python: no torch, and
PIL only for thumbnails.
"""

from __future__ import annotations

import re
import threading
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..browser import thumbs
from . import files
from .files import TaggerPathError

#: the most images one listing returns. A bigger folder still tags fine; it
#: is only the browser that stops here.
MAX_ITEMS = 20000

#: how many before/after pairs a bulk edit reports
MAX_SAMPLES = 5


class ReplacePair(BaseModel):
    find: str = ""
    replace: str = ""


class BulkEdit(BaseModel):
    """One pass over many tag files. Applied in the order listed here."""

    replace: list[ReplacePair] = Field(default_factory=list)
    remove: list[str] = Field(default_factory=list)
    prepend: list[str] = Field(default_factory=list)
    append: list[str] = Field(default_factory=list)
    #: match text inside a tag instead of the whole tag
    inside: bool = False
    case_sensitive: bool = False
    #: drop repeats last, keeping the first spelling and place of each
    dedupe: bool = False

    def is_empty(self) -> bool:
        return not (
            self.dedupe
            or any(pair.find.strip() for pair in self.replace)
            or _clean(self.remove)
            or _clean(self.prepend)
            or _clean(self.append)
        )


class ListBody(BaseModel):
    input_dir: str = ""


class TextBody(BaseModel):
    input_dir: str = ""
    rel: str = ""
    text: str = ""


class EditBody(ListBody):
    edit: BulkEdit = Field(default_factory=BulkEdit)
    #: limit the edit to these images. None means every image in the folder.
    rels: list[str] | None = None
    dry_run: bool = True


class RemoveTagBody(ListBody):
    tag: str = ""


class UndoBody(BaseModel):
    token: str = ""


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def resolve(root: Path, rel: str) -> Path:
    """The image *rel* names in one of *root*'s numbered folders, and nothing else."""
    text = (rel or "").replace("\\", "/").strip().lstrip("/")
    if not text:
        raise TaggerPathError("an image is required")
    try:
        path = (root / text).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise TaggerPathError(f"no such image: {rel}") from exc
    if not path.is_relative_to(root):
        raise TaggerPathError(f"not inside the dataset folder: {rel}")
    if not path.is_file() or path.suffix.lower() not in files.IMAGE_EXTENSIONS:
        raise TaggerPathError(f"not an image: {rel}")
    if not files.in_dataset(root, path):
        raise TaggerPathError(f"not in one of the numbered dataset folders: {rel}")
    return path


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:  # pragma: no cover - dataset_images only yields children
        return path.name


# ---------------------------------------------------------------------------
# listing, one file
# ---------------------------------------------------------------------------
def listing(input_dir: str) -> dict[str, Any]:
    """Every image and the text of its tag file, or None where there is none."""
    root = files.input_dir(input_dir)
    images = files.dataset_images(root)
    items = []
    with_txt = 0
    for image in images[:MAX_ITEMS]:
        txt = files.caption_path(image)
        text = files.read_txt(txt) if txt.is_file() else None
        if text is not None:
            with_txt += 1
        try:
            mtime = image.stat().st_mtime
        except OSError:  # deleted since the folder was read
            continue
        items.append({"rel": _relative(image, root), "text": text, "mtime": mtime})
    return {
        "input_dir": str(root),
        "count": len(images),
        "with_txt": with_txt,
        "truncated": len(images) > MAX_ITEMS,
        "items": items,
    }


def save_text(input_dir: str, rel: str, text: str) -> dict[str, Any]:
    """Write one image's tag file as the user typed it."""
    root = files.input_dir(input_dir)
    image = resolve(root, rel)
    files.write_txt(files.caption_path(image), text)
    return {"rel": _relative(image, root), "text": text}


def thumbnail(input_dir: str, rel: str, thumbs_dir: Path) -> Path | None:
    """A 256px thumbnail of one dataset image, made the first time it is asked for."""
    root = files.input_dir(input_dir)
    image = resolve(root, rel)
    row = {
        "root_id": f"tagger:{root}",
        "relpath": _relative(image, root),
        "mtime_ns": image.stat().st_mtime_ns,
    }
    return thumbs.thumb(thumbs_dir, row, image)


def image_file(input_dir: str, rel: str) -> Path:
    return resolve(files.input_dir(input_dir), rel)


# ---------------------------------------------------------------------------
# bulk edit
# ---------------------------------------------------------------------------
def _clean(items: list[str]) -> list[str]:
    return [item.strip() for item in items if item and item.strip()]


def split_tags(text: str) -> list[str]:
    """A tag file as a list. Commas separate tags; blank ones are dropped."""
    return [part.strip() for part in (text or "").split(",") if part.strip()]


def join_tags(tags: list[str]) -> str:
    return ", ".join(tags)


def _key(tag: str, case_sensitive: bool) -> str:
    return tag if case_sensitive else tag.casefold()


def edit_tags(tags: list[str], edit: BulkEdit) -> list[str]:
    """Run one bulk edit over one file's tags: replace, remove, prepend, append, dedupe."""
    result = list(tags)
    flags = 0 if edit.case_sensitive else re.IGNORECASE

    for pair in edit.replace:
        find = pair.find.strip()
        if not find:
            continue
        swap = pair.replace.strip()
        if edit.inside:
            pattern = re.compile(re.escape(find), flags)
            result = [pattern.sub(lambda _m, s=swap: s, tag) for tag in result]
        else:
            wanted = _key(find, edit.case_sensitive)
            result = [
                swap if _key(tag, edit.case_sensitive) == wanted else tag
                for tag in result
            ]
        result = [tag.strip() for tag in result if tag.strip()]

    removals = [_key(item, edit.case_sensitive) for item in _clean(edit.remove)]
    if removals:
        if edit.inside:
            result = [
                tag
                for tag in result
                if not any(r in _key(tag, edit.case_sensitive) for r in removals)
            ]
        else:
            gone = set(removals)
            result = [tag for tag in result if _key(tag, edit.case_sensitive) not in gone]

    # A tag being added moves rather than doubles: a trigger word already
    # somewhere in the file ends up first, once.
    for added, front in ((_clean(edit.prepend), True), (_clean(edit.append), False)):
        if not added:
            continue
        taken = {_key(tag, edit.case_sensitive) for tag in added}
        rest = [tag for tag in result if _key(tag, edit.case_sensitive) not in taken]
        result = added + rest if front else rest + added

    if edit.dedupe:
        result = dedupe_tags(result)

    return result


def dedupe_key(tag: str) -> str:
    """What makes two tags the same: case, edge spaces and _ vs space ignored."""
    return tag.strip().casefold().replace("_", " ")


def dedupe_tags(tags: list[str]) -> list[str]:
    """Drop repeats, keeping the first one as written and where it was."""
    seen: set[str] = set()
    kept: list[str] = []
    for tag in tags:
        key = dedupe_key(tag)
        if key in seen:
            continue
        seen.add(key)
        kept.append(tag)
    return kept


def bulk_edit(
    input_dir: str,
    edit: BulkEdit,
    rels: list[str] | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Apply *edit* to every existing tag file in scope. Images with no file are left alone."""
    if edit.is_empty():
        raise TaggerPathError("nothing to change: fill in at least one edit")
    root = files.input_dir(input_dir)
    images = files.dataset_images(root)
    if rels is not None:
        wanted = {rel.replace("\\", "/") for rel in rels}
        images = [image for image in images if _relative(image, root) in wanted]

    files_seen = 0
    missing = 0
    changed = 0
    samples: list[dict[str, str]] = []
    for image in images:
        txt = files.caption_path(image)
        if not txt.is_file():
            missing += 1
            continue
        files_seen += 1
        before = files.read_txt(txt)
        old = split_tags(before)
        new = edit_tags(old, edit)
        if new == old:
            continue
        changed += 1
        after = join_tags(new)
        if len(samples) < MAX_SAMPLES:
            samples.append(
                {"rel": _relative(image, root), "before": before.strip(), "after": after}
            )
        if not dry_run:
            files.write_txt(txt, after)
    return {
        "dry_run": dry_run,
        "images": len(images),
        "files": files_seen,
        "missing": missing,
        "changed": changed,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# one tag, the whole folder, with one step back
# ---------------------------------------------------------------------------
#: one rewritten file: where, its bytes before, its bytes after
_Change = tuple[Path, bytes, bytes]

#: the last removal, as (token, changes). Memory only, and only ever one.
_undo: tuple[str, list[_Change]] | None = None
_undo_lock = threading.Lock()


def _restore(changes: list[_Change]) -> int:
    """Put files back as they were. One changed or deleted since is left alone."""
    restored = 0
    for path, before, after in changes:
        try:
            if path.read_bytes() != after:
                continue
            path.write_bytes(before)
        except OSError:
            continue
        restored += 1
    return restored


def remove_tag(input_dir: str, tag: str) -> dict[str, Any]:
    """Take one tag, in every spelling :func:`dedupe_key` calls equal, out of every file.

    All or nothing: a file that cannot be written puts the earlier ones back.
    """
    global _undo
    wanted = dedupe_key(tag)
    if not wanted:
        raise TaggerPathError("a tag is required")
    root = files.input_dir(input_dir)
    with _undo_lock:
        changes: list[_Change] = []
        for image in files.dataset_images(root):
            txt = files.caption_path(image)
            if not txt.is_file():
                continue
            old = split_tags(files.read_txt(txt))
            new = [item for item in old if dedupe_key(item) != wanted]
            if new == old:
                continue
            after = join_tags(new).encode("utf-8")
            try:
                before = txt.read_bytes()
                txt.write_bytes(after)
            except OSError as exc:
                _restore(changes)
                raise TaggerPathError(
                    f"could not write {txt.name}, so the tag was not removed: {exc}"
                ) from exc
            changes.append((txt, before, after))
        if not changes:
            return {"changed": 0, "token": ""}
        token = uuid.uuid4().hex
        _undo = (token, changes)
        return {"changed": len(changes), "token": token}


def undo_remove(token: str) -> dict[str, Any]:
    """Reverse the last :func:`remove_tag`, once."""
    global _undo
    with _undo_lock:
        if _undo is None or _undo[0] != token:
            raise TaggerPathError("that removal can no longer be undone")
        changes = _undo[1]
        _undo = None
        restored = _restore(changes)
    return {"restored": restored, "skipped": len(changes) - restored}
