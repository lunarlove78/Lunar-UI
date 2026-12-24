"""Grid assembly: sizes with and without the legend, sub-grids, gaps, caps."""

import pytest
from PIL import Image

from lunar.engine import grid


def cell(size=32, colour=(200, 60, 60)):
    return Image.new("RGB", (size, size), colour)


def matrix(planes, rows, columns, size=32):
    return [
        [[cell(size) for _ in range(columns)] for _ in range(rows)]
        for _ in range(planes)
    ]


def test_a_single_cell_without_a_legend_is_the_cell_itself():
    grids = grid.assemble(matrix(1, 1, 1), draw_legend=False)
    assert grids.grid.size == (32, 32)
    assert len(grids.subgrids) == 1


def test_cells_are_laid_out_in_rows_and_columns():
    grids = grid.assemble(matrix(1, 2, 3), draw_legend=False)
    assert grids.grid.size == (3 * 32, 2 * 32)


def test_the_legend_adds_room_on_the_top_and_the_left():
    plain = grid.assemble(matrix(1, 2, 2), ["a", "b"], ["c", "d"], draw_legend=False)
    legended = grid.assemble(matrix(1, 2, 2), ["a", "b"], ["c", "d"], draw_legend=True)
    assert legended.grid.width > plain.grid.width
    assert legended.grid.height > plain.grid.height


def test_only_the_axes_in_use_take_up_room():
    x_only = grid.assemble(matrix(1, 1, 2), ["a", "b"], [], draw_legend=True)
    both = grid.assemble(matrix(1, 1, 2), ["a", "b"], ["row"], draw_legend=True)
    assert both.grid.width > x_only.grid.width
    assert both.grid.height == x_only.grid.height


def test_a_z_axis_makes_one_subgrid_per_plane():
    grids = grid.assemble(matrix(3, 2, 2), draw_legend=False)
    assert len(grids.subgrids) == 3
    assert all(sub.size == (2 * 32, 2 * 32) for sub in grids.subgrids)


def test_subgrids_are_joined_with_a_gap():
    grids = grid.assemble(matrix(3, 2, 2), draw_legend=False)
    expected = 3 * (2 * 32) + 2 * grid.SUBGRID_GAP
    assert grids.grid.size == (expected, 2 * 32)


def test_a_z_label_sits_above_each_subgrid():
    without = grid.assemble(matrix(2, 1, 1), z_labels=[], draw_legend=True)
    with_z = grid.assemble(matrix(2, 1, 1), z_labels=["Seed: 1", "Seed: 2"], draw_legend=True)
    assert with_z.grid.height > without.grid.height


def test_a_missing_cell_leaves_the_background_showing():
    cells = matrix(1, 1, 2)
    cells[0][0][1] = None
    grids = grid.assemble(cells, draw_legend=False)
    assert grids.grid.size == (2 * 32, 32)
    assert grids.grid.getpixel((48, 16)) == grid.BACKGROUND
    assert grids.grid.getpixel((16, 16)) != grid.BACKGROUND


def test_a_grid_of_nothing_but_holes_still_assembles():
    cells = [[[None, None], [None, None]]]
    grids = grid.assemble(cells, draw_legend=False)
    assert grids.grid.size[0] > 0 and grids.grid.size[1] > 0


def test_cells_of_different_sizes_are_squared_up():
    cells = [[[cell(32), cell(16)]]]
    grids = grid.assemble(cells, draw_legend=False)
    assert grids.grid.size == (64, 32)


def test_an_oversized_grid_is_scaled_down_to_fit():
    # 40 columns of 1024 px would be 40960 px wide
    cells = [[[cell(1024) for _ in range(40)]]]
    grids = grid.assemble(cells, draw_legend=False)
    assert grids.scale < 1.0
    assert grids.grid.width <= grid.MAX_SIDE
    assert grids.grid.width * grids.grid.height <= grid.MAX_PIXELS


def test_a_grid_within_the_limits_is_not_scaled():
    grids = grid.assemble(matrix(1, 2, 2, size=512), draw_legend=False)
    assert grids.scale == 1.0
    assert grids.grid.size == (1024, 1024)


def test_the_megapixel_cap_is_respected_too():
    # 14 x 14 cells of 1024 px is 205 MP: under the side limit, over the area
    cells = [[[cell(1024) for _ in range(14)] for _ in range(14)]]
    grids = grid.assemble(cells, draw_legend=False)
    assert grids.grid.width * grids.grid.height <= grid.MAX_PIXELS


def test_long_labels_are_wrapped_rather_than_clipped():
    from PIL import ImageDraw

    font = grid.load_font(14)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    text = "Checkpoint: a very long model name indeed goes here"
    wrapped = grid.wrap(probe, text, font, 80)
    assert "\n" in wrapped
    assert wrapped.replace("\n", " ") == text


def test_the_cell_matrix_helper_matches_the_plot_shape():
    empty = grid.cell_matrix((3, 2, 4))
    assert len(empty) == 4 and len(empty[0]) == 2 and len(empty[0][0]) == 3
    assert empty[0][0][0] is None
