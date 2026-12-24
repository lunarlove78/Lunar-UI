"""Read generation metadata back out of an image file.

This is the "PNG Info" job, done in the server process. Nothing here touches
the GPU or comfy: it is PIL for the container and
:func:`lunar.engine.infotext.parse` for the text, so dropping an image never
waits on the worker and never wakes a model.

Where the text lives depends on who wrote the file:

* PNG   -- a ``parameters`` tEXt/iTXt chunk, which is what A1111, Forge and we
           write. PIL surfaces both chunk types in ``img.info``.
* JPEG  -- EXIF ``UserComment`` (Exif IFD tag 0x9286), because JPEG has no
           tEXt. The tag carries an 8-byte encoding prefix; A1111 writes
           ``UNICODE\\0`` + UTF-16, and the byte order it lands in is not
           consistent between tools, so both are tried.
* WebP  -- either of the above, depending on the writer.

Anything that is not an A1111 infotext is not decoded, only *named*: a ComfyUI
workflow or a NovelAI blob is reported so the user knows the image is not empty,
rather than silently reading as "no parameters".
"""

from __future__ import annotations

import io
import json
from typing import Any

from ..core.log import get_logger

log = get_logger(__name__)

#: Refuse anything larger. Module-level so tests can shrink it.
MAX_BYTES = 50 * 1024 * 1024

#: Exif IFD pointer, and UserComment inside it.
_EXIF_IFD = 0x8769
_USER_COMMENT = 0x9286

#: Container bookkeeping, not metadata anyone wants listed.
_BORING = frozenset(
    {
        "dpi",
        "icc_profile",
        "exif",
        "jfif",
        "jfif_version",
        "jfif_unit",
        "jfif_density",
        "adobe",
        "adobe_transform",
        "progression",
        "progressive",
        "transparency",
        "gamma",
        "chromaticity",
        "srgb",
        "aspect",
        "loop",
        "duration",
        "background",
        "timestamp",
        "photoshop",
        "xmp",
        "interlace",
        "compression",
        "bits",
        "version",
    }
)

#: Metadata we recognise but cannot apply, and what to call it.
_FRIENDLY = {
    "prompt": "ComfyUI workflow",
    "workflow": "ComfyUI workflow",
}


class ImageInfoError(ValueError):
    """The bytes are not an image we can read."""


def _decode_user_comment(raw: Any) -> str:
    """Strip the EXIF UserComment encoding prefix and decode the rest."""
    if isinstance(raw, str):
        text = raw
        # Pillow sometimes hands the prefix back already decoded as latin-1.
        for prefix in ("UNICODE\x00", "ASCII\x00\x00\x00"):
            if text.startswith(prefix):
                text = text[len(prefix) :]
                break
        return text.replace("\x00", "").strip()
    if not isinstance(raw, (bytes, bytearray)):
        return ""

    data = bytes(raw)
    if data.startswith(b"ASCII\x00\x00\x00"):
        return data[8:].decode("utf-8", "replace").replace("\x00", "").strip()
    if data.startswith(b"UNICODE\x00"):
        body = data[8:]
        # A1111 goes through piexif, which dumps UTF-16 big-endian; plenty of
        # other tools write little-endian. Decode both and keep whichever
        # reads as text rather than as every other byte being NUL.
        candidates = []
        for order in ("utf-16-be", "utf-16-le"):
            try:
                candidates.append(body.decode(order))
            except UnicodeDecodeError:
                continue
        best = ""
        best_score = -1.0
        for text in candidates:
            if not text:
                continue
            score = sum(1 for ch in text if ch.isprintable() or ch.isspace())
            score /= len(text)
            if score > best_score:
                best, best_score = text, score
        return best.replace("\x00", "").strip()
    return data.decode("utf-8", "replace").replace("\x00", "").strip()


def _exif_user_comment(img) -> str:
    try:
        exif = img.getexif()
    except Exception:  # pragma: no cover - broken EXIF block
        return ""
    if not exif:
        return ""
    raw = None
    try:
        raw = exif.get_ifd(_EXIF_IFD).get(_USER_COMMENT)
    except Exception:  # pragma: no cover - Pillow variance
        raw = None
    if raw is None:
        raw = exif.get(_USER_COMMENT)
    if raw is None:
        return ""
    return _decode_user_comment(raw)


def _looks_like_infotext(text: str) -> bool:
    """Cheap gate so a stray comment is not handed to the parser as params."""
    return "Negative prompt:" in text or "Steps:" in text


def extract_infotext(img) -> tuple[str, str]:
    """Return ``(text, where)``; ``text`` is "" when the image carries none."""
    for key in ("parameters", "Parameters"):
        value = img.info.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), key

    comment = _exif_user_comment(img)
    if comment and _looks_like_infotext(comment):
        return comment, "exif"

    raw = img.info.get("comment")
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str) and _looks_like_infotext(raw):
        return raw.strip(), "comment"

    return "", ""


def _is_novelai(value: Any) -> bool:
    if not isinstance(value, str) or "NovelAI" not in value:
        return False
    try:
        json.loads(value)
    except ValueError:
        return "NovelAI" in value
    return True


def other_metadata(img, used: str) -> list[str]:
    """Name the metadata we found but cannot turn into fields."""
    names: list[str] = []
    for key, value in img.info.items():
        lowered = str(key).lower()
        if lowered in _BORING or key == used:
            continue
        if lowered in ("parameters",):
            continue
        if lowered == "comment" and _is_novelai(value):
            names.append("NovelAI metadata")
            continue
        friendly = _FRIENDLY.get(lowered)
        names.append(friendly if friendly else str(key))
    # Two ComfyUI keys ("prompt" and "workflow") name one thing.
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return seen


def read(data: bytes) -> dict[str, Any]:
    """Describe one image's generation metadata.

    Raises :class:`ImageInfoError` when the bytes are not a readable image.
    """
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except UnidentifiedImageError as exc:
        raise ImageInfoError("not an image we can read") from exc
    except Exception as exc:
        raise ImageInfoError(f"could not read that image: {exc}") from exc

    text, used = extract_infotext(img)

    params: dict[str, Any] | None = None
    if text:
        from ..engine import infotext as infotext_module

        try:
            parsed = infotext_module.parse(text)
        except Exception as exc:  # pragma: no cover - a parse must not 500
            log.warning("infotext parse failed: %s", exc)
            parsed = {}
        params = parsed or None

    return {
        "ok": True,
        "infotext": text or None,
        "params": params,
        "width": img.width,
        "height": img.height,
        "format": (img.format or "").upper() or None,
        "other": other_metadata(img, used),
    }
