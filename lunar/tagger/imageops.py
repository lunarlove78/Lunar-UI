"""File operations on dataset images: list with sizes, crop, flip, copy, delete.

These back the Image Edit tab and the crop tools of the Resize tab. Like the
rest of the Tagger they work in the dataset folder the user names, in place, on
the images in its numbered folders. Every image is named by its path *relative
to that folder* and goes through :func:`image_path` before anything is read or
written: no ``..``, no absolute paths, nothing that resolves (symlinks
included) outside the folder, nothing outside a numbered folder, and only image
extensions.

There is one step of undo, kept in a hidden folder beside the numbered ones,
where training does not look.

Every image write goes to a temp file in the same folder and is then moved over
the target with ``os.replace``, so a crash never leaves half an image. Pure
python and PIL: no torch, no worker.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable

from PIL import Image, ImageOps

from . import files
from .dataset import resolve as _resolve_in
from .files import TaggerPathError

#: the hidden folder in the dataset folder that holds what the last action changed
UNDO_DIR = ".lunar-undo"
UNDO_MANIFEST = "undo.json"

#: the most images one listing returns
MAX_ITEMS = 20000

#: the largest side a bucket crop may produce
MAX_SIDE = 16384

#: how far a crop box may stray outside the image before it is refused
BOX_TOLERANCE = 0.5

#: PIL format and save options per extension
_FORMATS: dict[str, tuple[str, dict[str, Any]]] = {
    ".jpg": ("JPEG", {"quality": 95}),
    ".jpeg": ("JPEG", {"quality": 95}),
    ".jfif": ("JPEG", {"quality": 95}),
    ".png": ("PNG", {}),
    ".webp": ("WEBP", {"quality": 95}),
    ".bmp": ("BMP", {}),
    ".gif": ("GIF", {}),
    ".tif": ("TIFF", {}),
    ".tiff": ("TIFF", {}),
}

#: formats that can carry an ICC profile, kept so colours do not shift
_ICC_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "TIFF"})

_DIGITS = re.compile(r"(\d+)")


class ImageOpsError(ValueError):
    """A request the operations refuse, with a message for the user."""


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def folder(raw: str) -> Path:
    """The dataset folder, resolved. Must exist and be a folder."""
    return files.input_dir(raw)


def image_path(root: Path, rel: str) -> Path:
    """The image *rel* names inside *root*, after every safety check."""
    text = (rel or "").strip()
    if not text:
        raise ImageOpsError("an image is required")
    if (
        text.startswith(("/", "\\"))
        or PureWindowsPath(text).drive
        or PureWindowsPath(text).is_absolute()
        or PurePosixPath(text).is_absolute()
    ):
        raise ImageOpsError(f"the image path must be relative to the folder: {rel}")
    if ".." in re.split(r"[\\/]+", text):
        raise ImageOpsError(f"the image path may not contain '..': {rel}")
    if Path(text).suffix.lower() not in files.IMAGE_EXTENSIONS:
        raise ImageOpsError(f"not an image: {rel}")
    try:
        return _resolve_in(root, text)
    except TaggerPathError as exc:
        raise ImageOpsError(str(exc)) from exc


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _caption(image: Path) -> Path:
    return image.with_suffix(".txt")


def natural_key(text: str) -> list[Any]:
    """Sort key that puts ``img2`` before ``img10``."""
    return [
        (0, int(part), "") if part.isdigit() else (1, 0, part.lower())
        for part in _DIGITS.split(text)
        if part != ""
    ]


# ---------------------------------------------------------------------------
# reading and writing
# ---------------------------------------------------------------------------
def entry(root: Path, path: Path) -> dict[str, Any]:
    """One image as the listing reports it."""
    stat = path.stat()
    header = files.header(path, stat)
    return {
        "rel": _relative(path, root),
        "name": path.name,
        "width": header.width,
        "height": header.height,
        "size": stat.st_size,
        "mtime": stat.st_mtime,
    }


def load(path: Path) -> Image.Image:
    """The whole image in memory, upright, detached from its file."""
    with Image.open(path) as img:
        img.load()
        icc = img.info.get("icc_profile")
        upright = ImageOps.exif_transpose(img)
        out = upright.copy()
    if icc:
        out.info["icc_profile"] = icc
    return out


def _prepare(img: Image.Image, fmt: str) -> Image.Image:
    if fmt == "JPEG" and img.mode not in ("RGB", "L", "CMYK"):
        if img.mode in ("RGBA", "LA", "P", "PA"):
            return img.convert("RGBA").convert("RGB")
        return img.convert("RGB")
    if fmt == "WEBP" and img.mode not in ("RGB", "RGBA"):
        return img.convert("RGBA" if "A" in img.getbands() or img.mode == "P" else "RGB")
    if fmt == "BMP" and img.mode not in ("1", "L", "P", "RGB", "RGBA"):
        return img.convert("RGB")
    return img


def save(
    img: Image.Image, dest: Path, icc: bytes | None = None, extra: dict[str, Any] | None = None
) -> None:
    """Write *img* to *dest* in the format its extension names, atomically.

    No EXIF is written: the pixels are already upright. *extra* adds to the
    format's own save options.
    """
    fmt, options = _FORMATS.get(dest.suffix.lower(), (None, {}))
    if fmt is None:
        raise ImageOpsError(f"not an image: {dest.name}")
    out = _prepare(img, fmt)
    options = {**options, **(extra or {})}
    if icc and fmt in _ICC_FORMATS:
        options["icc_profile"] = icc
    handle, tmp = tempfile.mkstemp(
        prefix=files.TEMP_PREFIX, suffix=dest.suffix, dir=str(dest.parent)
    )
    os.close(handle)
    try:
        out.save(tmp, format=fmt, **options)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_text(dest: Path, text: str) -> None:
    """Write a caption atomically."""
    handle, tmp = tempfile.mkstemp(prefix=".lunar-tmp-", suffix=".txt", dir=str(dest.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def numbered_path(path: Path) -> Path:
    """``name_1.ext``, ``name_2.ext``, ... the first whose image and caption are free."""
    n = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        if not candidate.exists() and not _caption(candidate).exists():
            return candidate
        n += 1


def _copy_caption(src: Path, dest: Path) -> None:
    caption = _caption(src)
    if caption.is_file():
        shutil.copy2(caption, _caption(dest))


# ---------------------------------------------------------------------------
# boxes
# ---------------------------------------------------------------------------
def _box(box: dict[str, Any], width: int, height: int) -> tuple[float, float, float, float]:
    """A crop box in source pixels, checked and clamped to the image."""
    try:
        left = float(box["left"])
        top = float(box["top"])
        right = float(box["right"])
        bottom = float(box["bottom"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ImageOpsError("the crop box needs left, top, right and bottom numbers") from exc
    tol = BOX_TOLERANCE
    if (
        left < -tol
        or top < -tol
        or right > width + tol
        or bottom > height + tol
    ):
        raise ImageOpsError(
            f"the crop box is outside the {width}x{height} image"
        )
    left, top = max(0.0, left), max(0.0, top)
    right, bottom = min(float(width), right), min(float(height), bottom)
    if right - left < 1 or bottom - top < 1:
        raise ImageOpsError("the crop box is empty")
    return left, top, right, bottom


# ---------------------------------------------------------------------------
# operations
# ---------------------------------------------------------------------------
def list_images(root: Path) -> dict[str, Any]:
    """Every image of the dataset with its size, folder by folder."""
    found = files.train_folder(root)
    undoable = undo_action(root)
    # Everything deleted is still a folder to undo in, not an error.
    if not found.subsets and undoable is None:
        raise files.no_folders_error(root)
    paths = [
        path
        for _, inside in found.subsets
        for path in sorted(inside, key=lambda p: natural_key(p.name))
    ]
    images = []
    for path in paths[:MAX_ITEMS]:
        try:
            images.append(entry(root, path))
        except (OSError, ValueError):
            continue  # not a readable image; the list skips it
    return {"dir": str(root), "images": images, "undo": undoable}


def bucket_crop(
    root: Path, rel: str, box: dict[str, Any], width: int, height: int
) -> dict[str, Any]:
    """Crop *box* and resize to exactly ``width x height``, replacing the file."""
    try:
        width, height = int(width), int(height)
    except (TypeError, ValueError) as exc:
        raise ImageOpsError("width and height must be whole numbers") from exc
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise ImageOpsError(f"width and height must be between 1 and {MAX_SIDE}")
    path = image_path(root, rel)
    img = load(path)
    region = _box(box, *img.size)
    out = img.resize((width, height), Image.Resampling.LANCZOS, box=region)
    with _Undo(root, "crop") as undo:
        undo.keep(path)
        save(out, path, img.info.get("icc_profile"))
    files.drop_latents([path])
    return entry(root, path)


def crop(root: Path, rel: str, box: dict[str, Any], duplicate: bool = False) -> dict[str, Any]:
    """Crop to *box* (no resize). With *duplicate* the result is a numbered copy."""
    path = image_path(root, rel)
    img = load(path)
    left, top, right, bottom = _box(box, *img.size)
    region = (round(left), round(top), round(right), round(bottom))
    if region[2] <= region[0] or region[3] <= region[1]:
        raise ImageOpsError("the crop box is empty")
    out = img.crop(region)
    dest = numbered_path(path) if duplicate else path
    with _Undo(root, "crop") as undo:
        undo.made(dest) if duplicate else undo.keep(path)
        save(out, dest, img.info.get("icc_profile"))
        if duplicate:
            _copy_caption(path, dest)
    files.drop_latents([dest])
    return {"rel": _relative(dest, root)}


def _paths(root: Path, rels: Iterable[str]) -> list[Path]:
    paths = [image_path(root, rel) for rel in rels]
    if not paths:
        raise ImageOpsError("no images were selected")
    return paths


def flip(
    root: Path, rels: list[str], duplicate: bool = False, vertical: bool = False
) -> dict[str, Any]:
    """Mirror each image left to right, or top to bottom with *vertical*."""
    written = []
    paths = _paths(root, rels)
    with _Undo(root, "flip") as undo:
        for path in paths:
            img = load(path)
            out = ImageOps.flip(img) if vertical else ImageOps.mirror(img)
            dest = numbered_path(path) if duplicate else path
            undo.made(dest) if duplicate else undo.keep(path)
            save(out, dest, img.info.get("icc_profile"))
            if duplicate:
                _copy_caption(path, dest)
            files.drop_latents([dest])
            written.append(_relative(dest, root))
    return {"rels": written}


def _turn(img: Image.Image, degrees: float) -> Image.Image:
    """*img* turned clockwise by 0 < *degrees* < 360, with no empty corners.

    Quarter turns only move pixels. Any other angle is cropped to the largest
    rectangle that lies wholly inside the turned image.
    """
    quarter = {
        90: Image.Transpose.ROTATE_270,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_90,
    }.get(degrees)
    if quarter is not None:
        return img.transpose(quarter)
    if img.mode not in ("L", "LA", "RGB", "RGBA", "CMYK"):
        clear = "A" in img.getbands() or "transparency" in img.info
        img = img.convert("RGBA" if clear else "RGB")
    width, height = img.size
    angle = math.radians(degrees)
    sin, cos = abs(math.sin(angle)), abs(math.cos(angle))
    long, short = max(width, height), min(width, height)
    if short <= 2 * sin * cos * long or abs(sin - cos) < 1e-9:
        # Two corners of the crop touch the long sides.
        half = short / 2
        w, h = (half / sin, half / cos) if width >= height else (half / cos, half / sin)
    else:
        spread = cos * cos - sin * sin
        w = (width * cos - height * sin) / spread
        h = (height * cos - width * sin) / spread
    turned = img.rotate(-degrees, Image.Resampling.BICUBIC, expand=True)
    # A pixel in from the edge, which is blended with the empty outside.
    w, h = max(1, math.floor(w) - 2), max(1, math.floor(h) - 2)
    left, top = round((turned.width - w) / 2), round((turned.height - h) / 2)
    return turned.crop((left, top, left + w, top + h))


def rotate(root: Path, rels: list[str], degrees: float) -> dict[str, Any]:
    """Turn each image clockwise by *degrees*; negative turns the other way."""
    if not math.isfinite(degrees) or degrees % 360 == 0:
        raise ImageOpsError("Enter a degree other than 0")
    paths = _paths(root, rels)
    written = []
    with _Undo(root, "rotate") as undo:
        for path in paths:
            img = load(path)
            out = _turn(img, degrees % 360)
            undo.keep(path)
            save(out, path, img.info.get("icc_profile"))
            files.drop_latents([path])
            written.append(_relative(path, root))
    return {"rels": written}


def duplicate(root: Path, rels: list[str]) -> dict[str, Any]:
    """A numbered copy of each image and its caption."""
    written = []
    paths = _paths(root, rels)
    with _Undo(root, "duplicate") as undo:
        for path in paths:
            dest = numbered_path(path)
            undo.made(dest)
            shutil.copy2(path, dest)
            _copy_caption(path, dest)
            written.append(_relative(dest, root))
    return {"rels": written}


def delete(root: Path, rels: list[str]) -> dict[str, Any]:
    """Take each image and its caption out of the dataset. Every path is checked first.

    The files are moved into the undo folder, not copied and removed, so it
    takes no longer for big images. A caption another image shares by name
    ("cat.png" beside "cat.jpg") stays.
    """
    paths = list(dict.fromkeys(_paths(root, rels)))
    going = set(paths)
    staying = {
        caption
        for folder_path in {path.parent for path in paths}
        for image in files.images_in(folder_path)
        if image not in going
        for caption in [_caption(image)]
    }
    with _Undo(root, "delete") as undo:
        undo.take(paths, staying)
    files.drop_latents(paths)
    return {"deleted": len(paths), "undo": "delete"}


# ---------------------------------------------------------------------------
# one step of undo
# ---------------------------------------------------------------------------
class _Undo:
    """What one action changed, kept in the hidden undo folder.

    Starting an action throws the previous step away, so there is only ever
    one. Images the action overwrites are copied before they change, deleted
    ones are moved here with their captions, and images it creates are only
    named. The manifest is written even when the action fails part way, so
    whatever did change can still be undone. Every file is opened and closed on
    the spot: nothing is held open between requests. The kept files carry no
    image extension, so nothing that looks for images takes them for some.
    """

    def __init__(self, root: Path, action: str) -> None:
        self.root = root
        self.action = action
        self.kept: list[dict[str, Any]] = []
        self.created: list[str] = []
        self.dir = root / UNDO_DIR

    def __enter__(self) -> "_Undo":
        clear_undo(self.root)
        self.dir.mkdir()
        return self

    def keep(self, path: Path) -> None:
        rel = _relative(path, self.root)
        if any(item["rel"] == rel for item in self.kept):
            return
        stash = f"{len(self.kept)}.image"
        shutil.copyfile(path, self.dir / stash)
        self.kept.append({"rel": rel, "stash": stash, "caption": None})

    def take(self, paths: list[Path], staying: set[Path]) -> None:
        """Move images and their captions here. Listed first, so a crash half
        way through the moves still leaves a record of where they belong."""
        moves: list[tuple[Path, Path]] = []
        gone = set(staying)
        for n, path in enumerate(paths):
            moves.append((path, self.dir / f"{n}.image"))
            caption = _caption(path)
            saved = None
            if caption not in gone and caption.is_file():
                gone.add(caption)
                saved = f"{n}.txt"
                moves.append((caption, self.dir / saved))
            self.kept.append(
                {"rel": _relative(path, self.root), "stash": f"{n}.image", "caption": saved}
            )
        self.write()
        for source, dest in moves:
            os.replace(source, dest)

    def made(self, path: Path) -> None:
        self.created.append(_relative(path, self.root))

    def write(self) -> None:
        manifest = {"action": self.action, "kept": self.kept, "created": self.created}
        write_text(self.dir / UNDO_MANIFEST, json.dumps(manifest))

    def __exit__(self, *_exc: Any) -> None:
        self.write()


def clear_undo(root: Path) -> None:
    folder_path = root / UNDO_DIR
    if folder_path.is_dir():
        shutil.rmtree(folder_path)


def _manifest(root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((root / UNDO_DIR / UNDO_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("action"), str) else None


def undo_action(root: Path) -> str | None:
    """The action that can be undone in *root*, or None."""
    manifest = _manifest(root)
    return manifest["action"] if manifest else None


def _undo_target(root: Path, rel: str) -> Path:
    """Where an image named in the undo manifest goes back: it may not exist now."""
    text = (rel or "").replace("\\", "/").strip()
    parts = text.split("/")
    if (
        not text
        or text.startswith("/")
        or PureWindowsPath(text).drive
        or ".." in parts
        or Path(text).suffix.lower() not in files.IMAGE_EXTENSIONS
    ):
        raise ImageOpsError(f"the undo record names a bad path: {rel}")
    path = (root / text).resolve()
    if not files.in_dataset(root.resolve(), path) or not path.parent.is_dir():
        raise ImageOpsError(f"the undo record names a bad path: {rel}")
    return path


def _restore(source: Path, dest: Path) -> None:
    """Copy *source* over *dest* through a temp file, with a fresh mtime."""
    handle, tmp = tempfile.mkstemp(prefix=".lunar-tmp-", suffix=dest.suffix, dir=str(dest.parent))
    os.close(handle)
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def undo(root: Path) -> dict[str, Any]:
    """Put back what the last action changed, then forget it."""
    manifest = _manifest(root)
    if manifest is None:
        raise ImageOpsError("Nothing to undo")
    for rel in manifest.get("created", []):
        path = _undo_target(root, rel)
        for item in (path, _caption(path)):
            if item.is_file():
                item.unlink()
    restored = []
    changed = []
    for item in manifest.get("kept", []):
        path = _undo_target(root, item["rel"])
        stash = root / UNDO_DIR / Path(item["stash"]).name
        if not stash.is_file():
            continue
        _restore(stash, path)
        # a caption written since then is newer than the one put away
        saved = root / UNDO_DIR / Path(item["caption"]).name if item.get("caption") else None
        if saved is not None and saved.is_file() and not _caption(path).exists():
            _restore(saved, _caption(path))
        changed.append(path)
        restored.append(item["rel"])
    files.drop_latents(changed)
    clear_undo(root)
    return {"action": manifest["action"], "rels": restored}


def tag_key(tag: str) -> str:
    """How tags are compared: case, spaces and underscores do not matter."""
    return " ".join(tag.replace("_", " ").lower().split())


def _split(text: str) -> list[str]:
    return [tag.strip() for tag in text.split(",") if tag.strip()]


def edit_captions(
    root: Path, rels: list[str], add: list[str], remove: list[str]
) -> dict[str, Any]:
    """Remove and add tags in each image's caption. Unchanged files are not written."""
    add_tags = [t.strip() for t in add if t and t.strip()]
    remove_keys = {tag_key(t) for t in remove if t and t.strip()}
    changed = 0
    for path in _paths(root, rels):
        caption = _caption(path)
        before = files.read_txt(caption) if caption.is_file() else ""
        tags = _split(before)
        kept = [t for t in tags if tag_key(t) not in remove_keys]
        present = {tag_key(t) for t in kept}
        for tag in add_tags:
            key = tag_key(tag)
            if key not in present:
                kept.append(tag)
                present.add(key)
        if kept == tags:
            continue
        write_text(caption, ", ".join(kept))
        changed += 1
    return {"changed": changed}


def thumbnail(path: Path, size: int) -> bytes:
    """A JPEG no larger than *size* on its long side, upright."""
    with Image.open(path) as opened:
        if opened.mode in ("P", "PA"):
            img = opened.convert("RGBA")
        else:
            # A JPEG is decoded at a fraction of its size, which is the time saved.
            opened.thumbnail((size, size), Image.Resampling.LANCZOS)
            img = ImageOps.exif_transpose(opened).copy()
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    if img.mode in ("RGBA", "LA", "PA", "P"):
        rgba = img.convert("RGBA")
        base = Image.new("RGB", rgba.size, (128, 128, 128))
        base.paste(rgba, mask=rgba.getchannel("A"))
        img = base
    elif img.mode != "RGB":
        img = img.convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()
