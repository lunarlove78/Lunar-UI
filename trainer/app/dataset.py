"""One train folder in, a list of sd-scripts subsets out.

LunarTrain asks for a single train folder. This module is the only place
that turns that folder into the ``[[datasets.subsets]]`` rows sd-scripts
wants, and the only place that counts images and reads their sizes. The
builder, the form's validation, the Dataset preview and the Dataset check
tool all call in here, so none of them can disagree with the others.

The train folder rule, one level deep and nothing else:

* every direct subfolder named ``<N>_<name>`` with N above zero, holding at
  least one image, is a dataset subset and trains N times per epoch;
* every other entry is ignored: a folder with no repeat count in its name,
  a counted folder with no images, ``_runs``, ``sample``, state folders;
* images lying loose in the train folder itself are ignored, because the
  train folder is also where checkpoints and samples land;
* no counted folder at all is an error, because there is nothing to train.

The Repeats field is an override, not a value: left blank every folder uses
the number in its own name, and a number there replaces all of them for
this run.

The regularisation folder is unchanged: it is a plain dataset folder, so it
still resolves as "images here, or one subset per subfolder of images".

Sizes come from the image header only (``Image.open(...).size`` never
decodes pixels), and every folder scan is cached on the folder's path,
mtime and entry count, so a re-render costs nothing.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The extensions sd-scripts itself accepts unconditionally
# (library/dataset.py IMAGE_EXTENSIONS). It also picks up .avif and .jxl when
# the matching Pillow plugin is installed; those are deliberately left out so
# the counts here can never be higher than what training will actually see.
IMAGE_EXT = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

# "3_mychar" -> 3 repeats of the "mychar" concept.
_PREFIX = re.compile(r"^(\d+)_(.+)$")

MISSING_EXAMPLES = 8


class DatasetError(Exception):
    pass


@dataclass
class Subset:
    """One resolved ``[[datasets.subsets]]`` row."""

    image_dir: str
    name: str
    num_repeats: int
    from_prefix: bool = False
    is_reg: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "image_dir": self.image_dir,
            "name": self.name,
            "num_repeats": self.num_repeats,
            "from_prefix": self.from_prefix,
            "is_reg": self.is_reg,
        }


@dataclass
class Resolved:
    subsets: list[Subset] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- helpers


def _int(value: Any, fallback: int = 1) -> int:
    try:
        n = int(float(str(value).strip()))
    except (TypeError, ValueError, AttributeError):
        return fallback
    return n


def repeats_of(value: Any) -> int:
    """The form's Repeats value, floored at 1."""
    return max(1, _int(value, 1))


def repeats_override(value: Any) -> int | None:
    """The Repeats field read as an override: ``None`` means "use the name".

    Blank, absent or unreadable all mean "each folder keeps the number in
    its own name". Anything that reads as a number overrides every folder,
    floored at 1 because zero repeats trains nothing.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        n = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    return max(1, n)


def caption_ext(value: Any) -> str:
    ext = "" if value is None else str(value).strip()
    if not ext:
        return ".txt"
    return ext if ext.startswith(".") else "." + ext


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXT


def _has_image(folder: Path) -> bool:
    try:
        for child in folder.iterdir():
            if child.is_file() and is_image(child):
                return True
    except OSError:
        return False
    return False


# ---------------------------------------------------------------- resolve


def resolve_dataset(
    folder: Any,
    repeats: Any = 1,
    *,
    is_reg: bool = False,
    label: str = "dataset_dir",
) -> Resolved:
    """Turn one folder into subsets. Never recurses past one level."""
    out = Resolved()
    raw = "" if folder is None else str(folder).strip()
    if not raw:
        out.errors.append(f"{label} is required.")
        return out

    try:
        base = Path(raw).expanduser().resolve()
    except OSError as exc:
        out.errors.append(f"{label}: {exc}")
        return out
    if not base.is_dir():
        out.errors.append(f"{label} is not a folder: {raw}")
        return out

    n = repeats_of(repeats)

    try:
        children = sorted(base.iterdir(), key=lambda c: c.name.lower())
    except OSError as exc:
        out.errors.append(f"{label}: could not read the folder: {exc}")
        return out

    loose = any(c.is_file() and is_image(c) for c in children)
    subdirs = [c for c in children if c.is_dir() and _has_image(c)]
    skipped = [
        c.name for c in children
        if c.is_dir() and c not in subdirs
    ]

    if subdirs:
        for d in subdirs:
            m = _PREFIX.match(d.name)
            if m and int(m.group(1)) > 0:
                out.subsets.append(Subset(
                    image_dir=str(d), name=d.name,
                    num_repeats=int(m.group(1)), from_prefix=True, is_reg=is_reg,
                ))
            else:
                out.subsets.append(Subset(
                    image_dir=str(d), name=d.name,
                    num_repeats=n, from_prefix=False, is_reg=is_reg,
                ))
        if loose:
            out.subsets.insert(0, Subset(
                image_dir=str(base), name=base.name,
                num_repeats=n, from_prefix=False, is_reg=is_reg,
            ))
            out.notes.append(
                "This folder holds loose images as well as subfolders of "
                "images, so the loose images train as their own subset."
            )
        if skipped:
            shown = ", ".join(sorted(skipped)[:4])
            more = "" if len(skipped) <= 4 else f" and {len(skipped) - 4} more"
            out.notes.append(
                f"Skipped {len(skipped)} subfolder"
                + ("" if len(skipped) == 1 else "s")
                + f" with no images: {shown}{more}."
            )
        return out

    if loose:
        out.subsets.append(Subset(
            image_dir=str(base), name=base.name,
            num_repeats=n, from_prefix=False, is_reg=is_reg,
        ))
        return out

    out.errors.append(
        f"{label}: no images here and none one level down. Point it at a "
        "folder of images, or at a folder whose subfolders hold the images."
    )
    return out


def resolve_train_dir(
    folder: Any,
    override: Any = None,
    *,
    label: str = "train_dir",
) -> Resolved:
    """Turn a train folder into subsets. Counted subfolders only."""
    out = Resolved()
    raw = "" if folder is None else str(folder).strip()
    if not raw:
        out.errors.append(f"{label} is required.")
        return out

    try:
        base = Path(raw).expanduser().resolve()
    except OSError as exc:
        out.errors.append(f"{label}: {exc}")
        return out
    if not base.is_dir():
        out.errors.append(f"{label} is not a folder: {raw}")
        return out

    try:
        children = sorted(base.iterdir(), key=lambda c: c.name.lower())
    except OSError as exc:
        out.errors.append(f"{label}: could not read the folder: {exc}")
        return out

    forced = repeats_override(override)
    loose = sum(1 for c in children if c.is_file() and is_image(c))

    ignored_empty: list[str] = []
    ignored_unnamed: list[str] = []

    for child in children:
        if not child.is_dir():
            continue
        m = _PREFIX.match(child.name)
        counted = bool(m) and int(m.group(1)) > 0
        if not counted:
            if _has_image(child):
                ignored_unnamed.append(child.name)
            continue
        if not _has_image(child):
            ignored_empty.append(child.name)
            continue
        own = int(m.group(1))
        out.subsets.append(Subset(
            image_dir=str(child),
            name=child.name,
            num_repeats=forced if forced is not None else own,
            from_prefix=forced is None,
        ))

    if not out.subsets:
        out.errors.append(
            f"{label}: no dataset folders found. Name them with a repeat "
            "count first, for example 1_mychar."
        )
        return out

    if forced is not None:
        out.notes.append(
            f"Repeats is set to {forced}, so every folder trains {forced} "
            "time" + ("" if forced == 1 else "s")
            + " this run and the numbers in their names are ignored."
        )

    if loose:
        out.notes.append(
            f"{loose} image" + ("" if loose == 1 else "s")
            + " lying loose in the train folder "
            + ("was" if loose == 1 else "were")
            + " ignored. Only subfolders with a repeat count in their name "
            "train, because the train folder is also where checkpoints and "
            "samples are written."
        )

    if ignored_unnamed:
        out.notes.append(
            _ignored_line(ignored_unnamed, "no repeat count in")
            + " Rename one to 1_" + ignored_unnamed[0].lstrip("_").lower()
            + " to train it."
        )
    if ignored_empty:
        out.notes.append(_ignored_line(ignored_empty, "no images in"))

    return out


def _ignored_line(names: list[str], why: str) -> str:
    shown = ", ".join(names[:4])
    more = "" if len(names) <= 4 else f" and {len(names) - 4} more"
    return (
        f"Ignored {len(names)} folder" + ("" if len(names) == 1 else "s")
        + f" with {why} "
        + ("its" if len(names) == 1 else "their")
        + f" name: {shown}{more}."
    )


def resolve_all(values: dict[str, Any]) -> Resolved:
    """Resolve the train folder and, if given, the regularisation folder."""
    if "train_dir" in values or "dataset_dir" not in values:
        out = resolve_train_dir(values.get("train_dir"), values.get("num_repeats"))
    else:
        # Read old API values without rewriting the user's dataset on disk.
        out = resolve_dataset(values.get("dataset_dir"), values.get("num_repeats"))
    reg = "" if values.get("reg_dataset_dir") is None else str(values["reg_dataset_dir"]).strip()
    if reg:
        got = resolve_dataset(
            reg,
            values.get("reg_num_repeats") or values.get("num_repeats"),
            is_reg=True,
            label="reg_dataset_dir",
        )
        out.subsets.extend(got.subsets)
        out.notes.extend(got.notes)
        out.errors.extend(got.errors)
    return out


# ---------------------------------------------------------------- scanning

_SCAN_LOCK = threading.Lock()
_SCAN_CACHE: dict[tuple, dict[str, Any]] = {}
_SCAN_CACHE_MAX = 64


def _image_size(path: Path) -> tuple[int, int] | None:
    """Width and height from the header only; no pixels are decoded."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow is a hard requirement
        return None
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return None


def _scan(folder: Path, ext: str) -> dict[str, Any]:
    """Count images, captions and sizes in one folder. Cached."""
    try:
        st = folder.stat()
        entries = sorted(folder.iterdir(), key=lambda c: c.name.lower())
    except OSError as exc:
        return {"error": str(exc), "images": 0, "captions": 0, "sizes": [],
                "missing": [], "unreadable": 0}

    key = (str(folder), st.st_mtime_ns, len(entries), ext)
    with _SCAN_LOCK:
        hit = _SCAN_CACHE.get(key)
    if hit is not None:
        return hit

    names: set[str] = {e.name for e in entries if e.is_file()}
    sizes: list[tuple[int, int]] = []
    missing: list[str] = []
    images = 0
    captions = 0
    unreadable = 0

    for p in entries:
        if not p.is_file() or not is_image(p):
            continue
        images += 1
        if (p.stem + ext) in names:
            captions += 1
        elif len(missing) < MISSING_EXAMPLES:
            missing.append(p.name)
        size = _image_size(p)
        if size is None:
            unreadable += 1
            continue
        sizes.append(size)

    out = {
        "error": None, "images": images, "captions": captions,
        "sizes": sizes, "missing": missing, "unreadable": unreadable,
    }
    with _SCAN_LOCK:
        if len(_SCAN_CACHE) >= _SCAN_CACHE_MAX:
            _SCAN_CACHE.clear()
        _SCAN_CACHE[key] = out
    return out


def clear_cache() -> None:
    with _SCAN_LOCK:
        _SCAN_CACHE.clear()


# ---------------------------------------------------------------- buckets


def parse_resolution(value: Any) -> tuple[int, int]:
    txt = "" if value is None else str(value).strip()
    nums = [int(n) for n in re.findall(r"\d+", txt)] or [1024]
    if len(nums) == 1:
        return nums[0], nums[0]
    return nums[0], nums[1]


def bucket_for(w: int, h: int, res_w: int, res_h: int, step: int = 64) -> tuple[int, int]:
    """The bucket sd-scripts would pick: same aspect, about the same area."""
    area = res_w * res_h
    ratio = w / h if h else 1.0
    bw = max(step, int(round((area * ratio) ** 0.5 / step)) * step)
    bh = max(step, int(round((area / ratio) ** 0.5 / step)) * step)
    return bw, bh


# ---------------------------------------------------------------- stats


def _blank_row(sub: Subset) -> dict[str, Any]:
    return {
        "name": sub.name,
        "image_dir": sub.image_dir,
        "num_repeats": sub.num_repeats,
        "from_prefix": sub.from_prefix,
        "is_reg": sub.is_reg,
        "images": 0,
        "captions": 0,
        "missing_captions": 0,
        "missing_examples": [],
        "unreadable": 0,
        "effective": 0,
        "max": None,
        "min": None,
        "avg": None,
        "error": None,
    }


def dataset_stats(
    values: dict[str, Any],
    *,
    buckets: bool = False,
) -> dict[str, Any]:
    """Text-only numbers for one train folder.

    ``values`` is the form's values dict (or any dict carrying
    ``train_dir``, ``num_repeats``, ``reg_dataset_dir``,
    ``caption_extension``, ``batch_size``, ``resolution`` and
    ``max_train_epochs``). Nothing about the images themselves is returned:
    no thumbnails, no captions, no tags.
    """
    ext = caption_ext(values.get("caption_extension"))
    bs = max(1, _int(values.get("batch_size"), 1))
    epochs = values.get("max_train_epochs")
    epochs = None if epochs in (None, "") else max(0, _int(epochs, 0)) or None
    res_w, res_h = parse_resolution(values.get("resolution") or "1024,1024")

    got = resolve_all(values)

    rows: list[dict[str, Any]] = []
    hist: dict[tuple[int, int], int] = {}
    tot_images = tot_captions = tot_effective = tot_unreadable = 0
    all_sizes: list[tuple[int, int]] = []

    for sub in got.subsets:
        row = _blank_row(sub)
        scan = _scan(Path(sub.image_dir), ext)
        if scan["error"]:
            row["error"] = scan["error"]
            rows.append(row)
            continue
        row["images"] = scan["images"]
        row["captions"] = scan["captions"]
        row["missing_captions"] = scan["images"] - scan["captions"]
        row["missing_examples"] = list(scan["missing"])
        row["unreadable"] = scan["unreadable"]
        row["effective"] = scan["images"] * sub.num_repeats
        sizes = scan["sizes"]
        if sizes:
            by_area = sorted(sizes, key=lambda wh: (wh[0] * wh[1], wh[0], wh[1]))
            row["min"] = list(by_area[0])
            row["max"] = list(by_area[-1])
            row["avg"] = [
                int(round(sum(w for w, _ in sizes) / len(sizes))),
                int(round(sum(h for _, h in sizes) / len(sizes))),
            ]
            all_sizes.extend(sizes)
            if buckets:
                for w, h in sizes:
                    k = bucket_for(w, h, res_w, res_h)
                    hist[k] = hist.get(k, 0) + sub.num_repeats
        tot_images += row["images"]
        tot_captions += row["captions"]
        tot_effective += row["effective"]
        tot_unreadable += row["unreadable"]
        rows.append(row)

    total: dict[str, Any] = {
        "images": tot_images,
        "captions": tot_captions,
        "missing_captions": tot_images - tot_captions,
        "unreadable": tot_unreadable,
        "effective": tot_effective,
        "max": None, "min": None, "avg": None,
    }
    if all_sizes:
        by_area = sorted(all_sizes, key=lambda wh: (wh[0] * wh[1], wh[0], wh[1]))
        total["min"] = list(by_area[0])
        total["max"] = list(by_area[-1])
        total["avg"] = [
            int(round(sum(w for w, _ in all_sizes) / len(all_sizes))),
            int(round(sum(h for _, h in all_sizes) / len(all_sizes))),
        ]

    steps = math.ceil(tot_effective / bs) if tot_effective else 0
    out: dict[str, Any] = {
        "subsets": [s.as_dict() for s in got.subsets],
        "rows": rows,
        "total": total,
        "notes": got.notes,
        "errors": got.errors,
        "caption_extension": ext,
        "batch_size": bs,
        "epochs": epochs,
        "resolution": [res_w, res_h],
        "steps_per_epoch": steps,
        "total_steps": steps * epochs if (epochs and steps) else None,
        # The same total at batch size 1: every image repeat is one step.
        "total_steps_bs1": tot_effective * epochs if (epochs and tot_effective) else None,
    }
    if buckets:
        out["buckets"] = [
            {"w": w, "h": h, "count": n}
            for (w, h), n in sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
    return out
