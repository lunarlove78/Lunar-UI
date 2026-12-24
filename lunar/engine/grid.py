"""Assembling an X/Y/Z plot's cells into grid images.

PIL only: no torch, no comfy. One sub-grid per Z value, laid out with the X
values across the top and the Y values down the left, and the sub-grids
joined side by side into the image the gallery shows first.

Cells that were never made -- an interrupted plot, or a cell that failed --
are left as background rather than shifting everything after them, so the
grid still reads as the table it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

#: the panel behind the cells, and the colour the labels are drawn in
BACKGROUND = (0x10, 0x0E, 0x0B)
FOREGROUND = (0xE9, 0xE3, 0xD4)

#: breathing room around label text, in pixels
MARGIN = 8
#: gap between neighbouring sub-grids
SUBGRID_GAP = 24

#: PNG's own ceiling is far higher, but no viewer copes past these
MAX_SIDE = 16384
MAX_PIXELS = 150_000_000

_FONT_CACHE: dict[int, Any] = {}


def load_font(size: int):
    """A legible bitmap font at *size*, whatever Pillow this is.

    ``ImageFont.load_default(size=...)`` arrived in Pillow 10.1. Older
    Pillows get a DejaVu truetype if one is installed, and failing that the
    fixed-size default -- the grid is still correct, just with smaller text.
    """
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]

    from PIL import ImageFont

    font = None
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except Exception:
            try:
                font = ImageFont.truetype("arial.ttf", size)
            except Exception:
                font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _measure(draw, text: str, font) -> tuple[int, int]:
    if not text:
        return (0, 0)
    box = draw.multiline_textbbox((0, 0), text, font=font, align="center")
    return (int(box[2] - box[0]), int(box[3] - box[1]))


def wrap(draw, text: str, font, width: int) -> str:
    """Break *text* on spaces so no line is wider than *width* pixels."""
    if not text:
        return ""
    words = str(text).split()
    if not words:
        return ""
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if _measure(draw, candidate, font)[0] <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return "\n".join(lines)


@dataclass
class Grids:
    """What an assembly produced: the joined image, plus each Z sub-grid."""

    grid: Any
    subgrids: list[Any]
    #: the factor every cell was scaled by (1.0 unless the grid was capped)
    scale: float = 1.0


def _cell_size(cells: Sequence[Sequence[Sequence[Any]]]) -> tuple[int, int]:
    width = height = 0
    for plane in cells:
        for row in plane:
            for image in row:
                if image is None:
                    continue
                width = max(width, image.width)
                height = max(height, image.height)
    return (width or 64, height or 64)


def _layout(
    columns: int,
    rows: int,
    cell_width: int,
    cell_height: int,
    left: int,
    top: int,
) -> tuple[int, int]:
    return (left + columns * cell_width, top + rows * cell_height)


def _fit_scale(
    columns: int,
    rows: int,
    planes: int,
    cell_width: int,
    cell_height: int,
) -> float:
    """How much every cell must shrink for the joined grid to be openable."""
    width = planes * columns * cell_width + max(0, planes - 1) * SUBGRID_GAP
    height = rows * cell_height
    if width <= 0 or height <= 0:
        return 1.0
    factor = 1.0
    if width > MAX_SIDE:
        factor = min(factor, MAX_SIDE / width)
    if height > MAX_SIDE:
        factor = min(factor, MAX_SIDE / height)
    if width * height > MAX_PIXELS:
        factor = min(factor, (MAX_PIXELS / (width * height)) ** 0.5)
    # The legend adds to both sides, so leave a little headroom rather than
    # landing exactly on the limit.
    return factor if factor >= 1.0 else factor * 0.98


def assemble(
    cells: Sequence[Sequence[Sequence[Any]]],
    x_labels: Sequence[str] | None = None,
    y_labels: Sequence[str] | None = None,
    z_labels: Sequence[str] | None = None,
    draw_legend: bool = True,
) -> Grids:
    """Lay ``cells[z][y][x]`` out as one grid image per Z, and join them.

    Every label list may be empty: an axis that is not in use simply has no
    heading, and a plot with no axes at all is a one-cell grid.
    """
    from PIL import Image, ImageDraw

    x_labels = list(x_labels or [])
    y_labels = list(y_labels or [])
    z_labels = list(z_labels or [])

    planes = max(1, len(cells))
    rows = max(1, max((len(plane) for plane in cells), default=1))
    columns = max(
        1,
        max((len(row) for plane in cells for row in plane), default=1),
    )

    cell_width, cell_height = _cell_size(cells)
    scale = _fit_scale(columns, rows, planes, cell_width, cell_height)
    if scale < 1.0:
        cell_width = max(1, int(cell_width * scale))
        cell_height = max(1, int(cell_height * scale))

    font_size = max(12, min(32, cell_height // 16))
    font = load_font(font_size)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    left = top = z_band = 0
    wrapped_x: list[str] = []
    wrapped_y: list[str] = []
    wrapped_z: list[str] = []

    if draw_legend:
        if y_labels:
            wrapped_y = [wrap(probe, text, font, cell_width) for text in y_labels]
            widest = max((_measure(probe, t, font)[0] for t in wrapped_y), default=0)
            left = min(cell_width, widest) + 2 * MARGIN
        if x_labels:
            wrapped_x = [wrap(probe, text, font, cell_width) for text in x_labels]
            tallest = max((_measure(probe, t, font)[1] for t in wrapped_x), default=0)
            top = tallest + 2 * MARGIN
        if z_labels:
            width_for_z = left + columns * cell_width
            wrapped_z = [wrap(probe, text, font, width_for_z) for text in z_labels]
            tallest = max((_measure(probe, t, font)[1] for t in wrapped_z), default=0)
            z_band = tallest + 2 * MARGIN

    sub_width, sub_height = _layout(columns, rows, cell_width, cell_height, left, top)
    sub_height += z_band

    subgrids: list[Any] = []
    for plane_index in range(planes):
        plane = cells[plane_index] if plane_index < len(cells) else []
        image = Image.new("RGB", (sub_width, sub_height), BACKGROUND)
        draw = ImageDraw.Draw(image)

        if z_band and plane_index < len(wrapped_z):
            _centre(draw, wrapped_z[plane_index], font, 0, 0, sub_width, z_band)

        offset_y = z_band
        if top:
            for column in range(min(columns, len(wrapped_x))):
                _centre(
                    draw,
                    wrapped_x[column],
                    font,
                    left + column * cell_width,
                    offset_y,
                    cell_width,
                    top,
                )
        if left:
            for row in range(min(rows, len(wrapped_y))):
                _centre(
                    draw,
                    wrapped_y[row],
                    font,
                    0,
                    offset_y + top + row * cell_height,
                    left,
                    cell_height,
                )

        for row in range(rows):
            cells_row = plane[row] if row < len(plane) else []
            for column in range(columns):
                cell = cells_row[column] if column < len(cells_row) else None
                if cell is None:
                    continue
                if (cell.width, cell.height) != (cell_width, cell_height):
                    cell = cell.resize((cell_width, cell_height), Image.LANCZOS)
                if cell.mode != "RGB":
                    cell = cell.convert("RGB")
                image.paste(
                    cell,
                    (left + column * cell_width, offset_y + top + row * cell_height),
                )
        subgrids.append(image)

    if len(subgrids) == 1:
        return Grids(grid=subgrids[0], subgrids=subgrids, scale=scale)

    joined_width = sum(s.width for s in subgrids) + SUBGRID_GAP * (len(subgrids) - 1)
    joined = Image.new("RGB", (joined_width, sub_height), BACKGROUND)
    cursor = 0
    for sub in subgrids:
        joined.paste(sub, (cursor, 0))
        cursor += sub.width + SUBGRID_GAP
    return Grids(grid=joined, subgrids=subgrids, scale=scale)


def _centre(draw, text: str, font, x: int, y: int, width: int, height: int) -> None:
    if not text:
        return
    text_width, text_height = _measure(draw, text, font)
    draw.multiline_text(
        (x + (width - text_width) // 2, y + (height - text_height) // 2),
        text,
        font=font,
        fill=FOREGROUND,
        align="center",
    )


def cell_matrix(shape: tuple[int, int, int]) -> list[list[list[Any]]]:
    """An empty ``[z][y][x]`` matrix for a plot of *shape* (x, y, z)."""
    columns, rows, planes = shape
    return [
        [[None for _ in range(columns)] for _ in range(rows)] for _ in range(planes)
    ]
