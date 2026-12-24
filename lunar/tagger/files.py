"""Finding the dataset's images, by the same folder rule training uses.

Unlike the rest of Lunar, the Tagger reads and writes a folder the *user*
names, which is the only place in the app that is allowed outside the project
root. Image Edit, Resize and Tag all work in place on that one folder, and it
is the folder Train is given: every direct subfolder named ``<N>_<name>`` with
N above zero that holds images is part of the dataset, and nothing else is.
Loose images, folders with no repeat count and anything nested deeper are left
alone. ``trainer/app/dataset.py`` has the same rule for the training side; the
trainer runs in its own Python, so neither can import the other.
"""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

#: what counts as an image. Matches the Tagger's source project, plus nothing
#: the backends cannot open with PIL.
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".gif",
        ".jfif",
        ".tif",
        ".tiff",
    }
)


class TaggerPathError(ValueError):
    """A folder the user named that cannot be used."""


def input_dir(raw: str) -> Path:
    """Resolve and check the folder to read. Must already exist."""
    text = (raw or "").strip().strip('"')
    if not text:
        raise TaggerPathError("an input folder is required")
    path = Path(text).expanduser()
    try:
        path = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise TaggerPathError(f"input folder does not exist: {text}") from exc
    if not path.is_dir():
        raise TaggerPathError(f"input folder is not a folder: {text}")
    return path


#: "3_mychar" is the "mychar" images, 3 repeats an epoch
_NUMBERED = re.compile(r"^(\d+)_(.+)$")

#: a half-written image, on its way to being moved into place
TEMP_PREFIX = ".lunar-tmp-"


def is_numbered(name: str) -> bool:
    match = _NUMBERED.match(name)
    return match is not None and int(match.group(1)) > 0


def is_image_name(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS and not name.startswith(
        TEMP_PREFIX
    )


def images_in(folder: Path) -> list[Path]:
    """The images directly inside *folder*, sorted, so a job is reproducible."""
    with os.scandir(folder) as entries:
        return sorted(
            folder / entry.name
            for entry in entries
            if is_image_name(entry.name) and entry.is_file()
        )


@dataclass
class TrainFolder:
    """What the numbered-folder rule makes of one folder."""

    root: Path
    #: (subfolder, its images), in name order. Never one with no images.
    subsets: list[tuple[Path, list[Path]]] = field(default_factory=list)
    #: numbered, but holding no images
    empty: list[str] = field(default_factory=list)
    #: holding images, but with no repeat count
    unnamed: list[str] = field(default_factory=list)
    loose: int = 0

    @property
    def images(self) -> list[Path]:
        return [image for _, found in self.subsets for image in found]

    def notes(self) -> list[str]:
        """What was left out, for the line under the folder box."""
        out = []
        if self.unnamed:
            out.append(f"Skipped, no repeat number: {_names(self.unnamed)}")
        if self.empty:
            out.append(f"Skipped, no images: {_names(self.empty)}")
        if self.loose:
            noun = "image" if self.loose == 1 else "images"
            out.append(f"Skipped {self.loose} loose {noun}")
        return out


def _names(names: list[str]) -> str:
    more = "" if len(names) <= 4 else f" and {len(names) - 4} more"
    return ", ".join(names[:4]) + more


def train_folder(root: Path) -> TrainFolder:
    """Sort *root*'s direct subfolders into the dataset and the rest."""
    found = TrainFolder(root)
    try:
        children = sorted(root.iterdir(), key=lambda child: child.name.lower())
        for child in children:
            if not child.is_dir():
                found.loose += is_image_name(child.name)
                continue
            if child.name.startswith("."):
                continue  # Image Edit's undo folder, and other tools' own
            images = images_in(child)
            if is_numbered(child.name):
                if images:
                    found.subsets.append((child, images))
                else:
                    found.empty.append(child.name)
            elif images:
                found.unnamed.append(child.name)
    except OSError as exc:
        raise TaggerPathError(f"could not read the folder: {exc}") from exc
    return found


def no_folders_error(root: Path) -> TaggerPathError:
    if is_numbered(root.name):
        return TaggerPathError(
            f"{root.name} is one numbered folder. Use the folder that holds it: {root.parent}"
        )
    return TaggerPathError(
        "No dataset folders found. Name them with a repeat count first, for example 1_mychar."
    )


def dataset_images(root: Path) -> list[Path]:
    """Every image of the dataset under *root*. Raises when there is none."""
    images = train_folder(root).images
    if not images:
        raise no_folders_error(root)
    return images


def in_dataset(root: Path, path: Path) -> bool:
    """True for a file directly inside one of *root*'s numbered folders."""
    return path.parent.parent == root and is_numbered(path.parent.name)


def caption_path(image: Path) -> Path:
    """The tag file beside *image*, which is where training reads it."""
    return image.with_suffix(".txt")


def count_existing(images: list[Path]) -> int:
    """How many of *images* already have a tag file."""
    return sum(1 for image in images if caption_path(image).exists())


# ---------------------------------------------------------------------------
# image headers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Header:
    #: as displayed: EXIF orientations 5 to 8 swap the sides
    width: int
    height: int
    transparent: bool
    animated: bool


_headers: OrderedDict[str, tuple[tuple[int, int], Header]] = OrderedDict()
_headers_lock = Lock()
_HEADERS_MAX = 50_000


def header(path: Path, stat: os.stat_result | None = None) -> Header:
    """One image's size, from its header, remembered until the file changes.

    A PNG is asked for its EXIF only when the header has some: PIL decodes the
    whole picture to look for a late one, which made reading a folder take
    many times longer than it should.
    """
    from PIL import Image

    stat = stat or path.stat()
    version = (stat.st_mtime_ns, stat.st_size)
    key = str(path)
    with _headers_lock:
        kept = _headers.get(key)
        if kept is not None and kept[0] == version:
            _headers.move_to_end(key)
            return kept[1]
    with Image.open(path) as img:
        width, height = img.size
        orientation: Any = None
        if img.format != "PNG" or "exif" in img.info:
            try:
                orientation = img.getexif().get(0x0112)
            except Exception:  # pragma: no cover - a broken EXIF block
                orientation = None
        if orientation in (5, 6, 7, 8):
            width, height = height, width
        found = Header(
            width,
            height,
            transparent=img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info,
            animated=bool(getattr(img, "is_animated", False)),
        )
    with _headers_lock:
        _headers[key] = (version, found)
        while len(_headers) > _HEADERS_MAX:
            _headers.popitem(last=False)
    return found


# ---------------------------------------------------------------------------
# training's own cache
# ---------------------------------------------------------------------------
#: "cat_0512x0768_sdxl.npz": sd-scripts' encoded copy of cat.png
_LATENTS = re.compile(r"^(.+)_\d{4,}x\d{4,}_[A-Za-z0-9]+\.npz$")


def drop_latents(images: list[Path]) -> None:
    """Remove training's cached copies of images whose pixels just changed.

    Training trusts such a file as long as its size fits, so a flipped image
    would go on training as it was before. It is made again on the next run.
    """
    stems: dict[Path, set[str]] = {}
    for image in images:
        stems.setdefault(image.parent, set()).add(image.stem.lower())
    for folder, wanted in stems.items():
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in names:
            match = _LATENTS.match(name)
            if match and match.group(1).lower() in wanted:
                try:
                    (folder / name).unlink()
                except OSError:  # in use by a running training
                    pass


def write_txt(path: Path, text: str) -> None:
    """Write one caption file, creating the folder it belongs in."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_txt(path: Path) -> str:
    """The existing caption, or "" when there is none we can read."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
