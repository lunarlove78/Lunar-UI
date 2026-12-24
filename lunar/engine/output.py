"""Writing finished images to disk.

One folder per day, and nothing below it:

    outputs/260922/t2i-260922-67890.png

Everything a day produced -- generations, img2img, inpaints, Extras upscales
and X/Y/Z grids alike -- lands side by side in that one folder. The prefix
says which tab wrote it, the middle group repeats the day so a file stays
identifiable once it has been moved somewhere else, and the last group is
the final five digits of the seed. A second image with the same seed on the
same day gets ``-2``, ``-3`` and so on. The parameters go into the PNG's
``parameters`` tEXt chunk, uncompressed, exactly as A1111 writes them.
"""

from __future__ import annotations

import threading
from datetime import date
from pathlib import Path
from typing import Any

from ..core.log import get_logger
from ..core.settings import get_settings

log = get_logger(__name__)

_lock = threading.Lock()

#: job kind -> the filename prefix that says which tab wrote the image. The
#: keys are what callers pass as ``kind``. Every kind writes to the same day
#: folder; only the prefix tells them apart.
_KINDS: dict[str, str] = {
    "txt2img": "t2i",
    "img2img": "i2i",
    "inpaint": "inpa",
    "extras": "ext",
    # a picture that was drawn rather than generated, saved from the Sketch tab
    "sketch": "skt",
    "txt2img-grids": "t2i-grid",
    "img2img-grids": "i2i-grid",
}

#: The fallback JPEG quality, used when ``saving.jpg_quality`` is missing or
#: unreadable. 92 is A1111's default for the same job.
JPEG_QUALITY = 92


def jpeg_quality() -> int:
    """``saving.jpg_quality``, clamped to what PIL will accept."""
    value = get_settings().get_int("saving.jpg_quality", JPEG_QUALITY)
    return min(100, max(1, value))


def always_jpg() -> bool:
    """``saving.always_jpg``: write every output as JPEG, not just grids."""
    return get_settings().get_bool("saving.always_jpg", False)

#: Exif IFD pointer, and UserComment inside it -- where A1111 puts the
#: infotext when the container has no text chunk.
_EXIF_IFD = 0x8769
_USER_COMMENT = 0x9286


def _jpeg_exif(infotext: str):
    """An EXIF block carrying *infotext* the way A1111 writes it."""
    from PIL import Image

    exif = Image.Exif()
    if infotext:
        payload = b"UNICODE\x00" + infotext.encode("utf-16-be")
        exif.get_ifd(_EXIF_IFD)[_USER_COMMENT] = payload
    return exif


def outputs_root() -> Path:
    return get_settings().get_path("paths.outputs", "outputs")


def day_stamp() -> str:
    """Today as ``YYMMDD``: the day folder, and part of every filename."""
    return date.today().strftime("%y%m%d")


def prefix_for(kind: str) -> str:
    """The filename prefix that says which tab wrote the image."""
    return _KINDS.get(kind, _KINDS["txt2img"])


def day_folder(kind: str = "txt2img") -> Path:
    """Today's folder under the outputs root. Every *kind* shares it.

    *kind* is still accepted, and still named by callers, because it is the
    filename prefix that distinguishes them now -- not a folder.
    """
    folder = outputs_root() / day_stamp()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def seed_tail(seed: int) -> str:
    """The last five digits of *seed*, which is what names an image."""
    return str(abs(int(seed)))[-5:]


def save_image(
    image,
    infotext: str,
    seed: int,
    kind: str = "txt2img",
    jpeg: bool = False,
) -> dict[str, Any]:
    """Write one PIL image plus its infotext. Returns paths for the API.

    PNG with a ``parameters`` text chunk by default. With *jpeg* the image is
    written as a JPEG instead and the infotext goes into EXIF ``UserComment``;
    that is what grids use, because a 20x20 grid as PNG is enormous, and what
    ``saving.always_jpg`` turns on for everything else as well.
    """
    from PIL import PngImagePlugin

    jpeg = bool(jpeg) or always_jpg()
    folder = day_folder(kind)
    suffix = "jpg" if jpeg else "png"
    stem = f"{prefix_for(kind)}-{day_stamp()}-{seed_tail(seed)}"
    with _lock:
        path = folder / f"{stem}.{suffix}"
        taken = 1
        while path.exists():
            taken += 1
            path = folder / f"{stem}-{taken}.{suffix}"
        # Claim the name while we still hold the lock.
        path.touch()

    if jpeg:
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(
            path,
            format="JPEG",
            quality=jpeg_quality(),
            exif=_jpeg_exif(infotext),
        )
    else:
        metadata = PngImagePlugin.PngInfo()
        if infotext:
            metadata.add_text("parameters", infotext)
        image.save(path, format="PNG", pnginfo=metadata, compress_level=4)

    # Always relative to the outputs root, never to the project root: the
    # folder is allowed to live anywhere, including another drive. The
    # "outputs/" prefix is what the server's static mount is called, so the
    # default layout still yields exactly "outputs/<day>/<file>".
    inside = path.resolve().relative_to(outputs_root().resolve()).as_posix()
    relative = f"outputs/{inside}"
    return {
        "path": str(path),
        "relative": relative,
        "url": "/" + relative,
        "name": path.name,
    }


def tensor_to_images(tensor) -> list:
    """comfy's BHWC float tensor in 0..1 -> a list of PIL images."""
    import numpy as np
    from PIL import Image

    out = []
    array = tensor.detach().float().cpu().numpy()
    for frame in array:
        clipped = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        out.append(Image.fromarray(clipped[:, :, :3]))
    return out
