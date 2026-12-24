"""Re-encode a picture as a JPG that carries nothing but its pixels.

No prompt or parameters, no EXIF, no comments, no colour profile. The
orientation tag and any embedded profile are applied to the pixels first, so
the copy looks the same as the original once they are gone. Transparency is
flattened onto white. Animated files keep their first frame.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

QUALITY = 90


def _srgb(picture: Image.Image, icc: bytes | None) -> Image.Image:
    if not icc:
        return picture
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        target = ImageCms.createProfile("sRGB")
        return ImageCms.profileToProfile(picture, source, target, outputMode=picture.mode) or picture
    except (ImageCms.PyCMSError, OSError, ValueError):
        return picture


def clean_pixels(source: Path) -> Image.Image:
    """A fresh RGB image holding only *source*'s pixels."""
    with Image.open(source) as opened:
        opened.seek(0)
        icc = opened.info.get("icc_profile")
        picture = ImageOps.exif_transpose(opened) or opened
        alpha = picture.mode in ("RGBA", "LA", "PA") or (
            picture.mode == "P" and "transparency" in picture.info
        )
        picture = picture.convert("RGBA" if alpha else "RGB")
        picture = _srgb(picture, icc)
        if alpha:
            flat = Image.new("RGB", picture.size, (255, 255, 255))
            flat.paste(picture, mask=picture.getchannel("A"))
            picture = flat
        # Built from raw bytes so no info dict (and no profile) can follow along.
        return Image.frombytes("RGB", picture.size, picture.convert("RGB").tobytes())


def write_clean_jpg(source: Path, target: Path) -> Path:
    """Write the clean copy to *target*, replacing it atomically."""
    picture = clean_pixels(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(suffix=".jpg", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as out:
            picture.save(out, "JPEG", quality=QUALITY, optimize=True)
        os.replace(temp, target)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
    return target
