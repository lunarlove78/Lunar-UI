"""Thumbnails for the Image Browser grid.

One 256px WebP per indexed file, named after a digest of
``root_id:relpath:mtime_ns`` so editing an image in place produces a new name
rather than a stale picture. Generated on demand, never ahead of time: a
100,000 image folder should cost nothing until it is looked at.

A semaphore caps concurrent decodes. This is the one place in the module that
does decode pixels, and eight 4K PNGs at once is enough to notice.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any, Mapping

from ..core.log import get_logger

log = get_logger(__name__)

#: Longest side of a generated thumbnail, in pixels.
SIZE = 256

#: WebP quality. 80 is visually clean at this size and roughly a tenth the
#: bytes of the PNG it came from.
QUALITY = 80

#: How many thumbnails may be decoded at once.
_gate = threading.BoundedSemaphore(4)


def _key(row: Mapping[str, Any]) -> str:
    raw = f"{row['root_id']}:{row['relpath']}:{row['mtime_ns']}"
    return hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()


def path_for(thumbs_dir: Path, row: Mapping[str, Any]) -> Path:
    """Where this row's thumbnail lives, whether or not it exists yet."""
    return Path(thumbs_dir) / f"{_key(row)}.webp"


def thumb(thumbs_dir: Path, row: Mapping[str, Any], source: Path) -> Path | None:
    """Return the thumbnail for *row*, generating it if it is not there yet."""
    target = path_for(thumbs_dir, row)
    if target.is_file() and target.stat().st_size > 0:
        return target
    if not source.is_file():
        return None

    from PIL import Image

    target.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the target and rename, so a crash mid-encode cannot leave a
    # truncated file that would then be served forever.
    temporary = target.with_name(f"{target.stem}.{threading.get_ident()}.tmp")
    with _gate:
        try:
            with Image.open(source) as img:
                # draft() lets the JPEG decoder skip straight to a smaller
                # scale, which is several times faster than a full decode.
                try:
                    img.draft("RGB", (SIZE, SIZE))
                except Exception:  # pragma: no cover - format without draft
                    pass
                img = img.convert("RGBA" if _has_alpha(img) else "RGB")
                img.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
                img.save(temporary, "WEBP", quality=QUALITY, method=4)
            temporary.replace(target)
        except Exception as exc:
            log.debug("browser: thumbnail failed for %s: %s", source, exc)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - locked file
                pass
            return None
    return target


def _has_alpha(img) -> bool:
    return img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info


def delete(thumbs_dir: Path, row: Mapping[str, Any]) -> None:
    """Remove one row's thumbnail. Missing is success."""
    try:
        path_for(thumbs_dir, row).unlink(missing_ok=True)
    except OSError as exc:  # pragma: no cover - locked file
        log.debug("browser: cannot remove thumbnail: %s", exc)
