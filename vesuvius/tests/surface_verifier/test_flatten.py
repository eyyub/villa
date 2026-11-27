"""Flat layouts from 3D points alone, on surfaces whose true layout is known."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from vesuvius.surface_verifier.flatten import (
    cut_window,
    distortion_of,
    flatten,
    grid_points,
    grid_triangles,
    left_out,
    pixel_points,
    reflatten_patch,
    rigid_fit,
    spacing_of,
)
from vesuvius.surface_verifier.geometry import MeshPatch

RADIUS = 300.0


def uneven(count: int, length: float, wobble: float) -> np.ndarray:
    """``count`` positions from 0 to ``length`` whose spacing varies by about ``wobble``."""
    t = np.linspace(0.0, 1.0, count)
    return length * (t + wobble * np.sin(2 * np.pi * t) / (2 * np.pi))


def cylinder(count: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """An unevenly sampled piece of a cylinder and its true flat layout (height, arc length)."""
    height, arc = np.meshgrid(uneven(count, 460.0, 0.3), uneven(count, 460.0, 0.5), indexing="ij")
    angle = arc / RADIUS
    xyz = np.stack([RADIUS * np.cos(angle), RADIUS * np.sin(angle), height], axis=-1)
    return xyz, np.stack([height, arc], axis=-1)


def fitted_error(layout: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Distances between two layouts of the same points after the best rigid fit."""
    a, b = layout.reshape(-1, 2), truth.reshape(-1, 2)
    rotation, shift = rigid_fit(a, b)
    return np.linalg.norm(a @ rotation.T + shift - b, axis=1)


def bump(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A surface that cannot be flattened without stretch."""
    return np.stack([x, y, 40.0 * np.sin(x / 150.0) * np.cos(y / 180.0)], axis=-1)


def test_rigid_fit_recovers_a_rotation_and_never_mirrors():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(40, 2))
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    rotation, shift = rigid_fit(points, points @ turn.T + [3.0, -2.0])
    assert rotation == pytest.approx(turn) and shift == pytest.approx([3.0, -2.0])
    rotation, _ = rigid_fit(points, points * [1.0, -1.0])  # a mirror image: the best rotation, not the mirror
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_triangles_cover_each_cell_twice():
    valid = np.ones((3, 4), bool)
    valid[0, 0] = False
    faces, weight = grid_triangles(valid)
    assert len(faces) == 4 * 5 and (weight == 0.5).all()  # five cells with four valid corners
    assert 0 not in faces


def test_an_uneven_cylinder_flattens_to_its_true_layout():
    xyz, truth = cylinder()
    valid = np.ones(xyz.shape[:2], bool)
    # The grid's own layout, rows and columns at an even spacing, is far from the truth.
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in valid.shape), indexing="ij"), axis=-1) * spacing_of(xyz, valid)
    assert fitted_error(grid, truth).max() > 20.0
    layout = flatten(xyz, valid)
    assert layout.converged and layout.ok.all() and layout.distortion < 1e-6
    # What is left is the mesh's: its triangles cut the bend short, by more where cells are wider.
    assert fitted_error(layout.uv, truth).max() < 0.1  # voxels
    # The window stays where it was: fitted to the incoming grid, not turned or moved away.
    assert np.abs(layout.uv - grid).mean() < 25.0


def test_the_layout_does_not_depend_on_the_incoming_grid():
    count, size = 25, 480.0
    even = np.linspace(0.0, size, count)
    ax, ay = np.meshgrid(even, even, indexing="ij")
    # The same region sampled at other points: same border, interior slid by up to about 15%.
    fade = np.sin(np.pi * ax / size) * np.sin(np.pi * ay / size)
    bx = ax + 12.0 * fade * np.sin(2 * np.pi * ay / size + 0.4)
    by = ay + 12.0 * fade * np.cos(2 * np.pi * ax / size + 1.1)
    valid = np.ones((count, count), bool)
    first, second = flatten(bump(ax, ay), valid), flatten(bump(bx, by), valid)
    assert first.converged and second.converged and 0 < first.distortion < 1e-2

    step = size / (count - 1)
    rows, cols = (bx / step).ravel(), (by / step).ravel()  # the second grid's points, in the first grid's cells
    same_points = np.stack(
        [ndimage.map_coordinates(first.uv[..., k], [rows, cols], order=3) for k in (0, 1)], axis=-1
    )
    incoming = fitted_error(np.stack([ax, ay], axis=-1), np.stack([bx, by], axis=-1))
    assert incoming.max() > 8.0  # the two grids put the same papyrus up to this far apart
    # The two meshes approximate the surface with different triangles: that much remains
    # (it halves with the cell size), most of it in the cells along the border.
    error = fitted_error(second.uv, same_points).reshape(count, count)
    assert error.max() < 0.5 and error[3:-3, 3:-3].max() < 0.15


def test_missing_vertices_and_separate_pieces_are_left_out():
    xyz, _ = cylinder(20)
    valid = np.ones(xyz.shape[:2], bool)
    valid[8:11, 8:11] = False  # a hole
    valid[:, 15] = False  # cuts a strip of four columns off
    xyz = xyz.copy()
    xyz[3, 3] = np.nan  # a missing point not marked as such
    layout = flatten(xyz, valid)
    assert layout.converged and layout.distortion < 1e-6
    assert not layout.ok[9, 9] and not layout.ok[3, 3] and not layout.ok[:, 15:].any()
    assert layout.ok[:, :15].sum() == 20 * 15 - 9 - 1
    assert np.isfinite(layout.uv[layout.ok]).all() and np.isnan(layout.uv[~layout.ok]).all()
    with pytest.raises(ValueError):
        flatten(xyz, np.zeros_like(valid))


def test_flipped_triangles_are_reported_as_infinite_distortion():
    identity = np.tile(np.eye(2), (3, 1, 1))
    assert distortion_of(identity, np.ones(3)) == 0.0
    stretched = identity * [[1.1], [1.0]]
    assert distortion_of(stretched, np.ones(3)) == pytest.approx(1.1**2 + 1.1**-2 - 2.0)
    identity[1] = [[1.0, 0.0], [0.0, -1.0]]
    assert distortion_of(identity, np.ones(3)) == float("inf")


def test_windows_that_cannot_be_one_flat_image_are_left_out():
    xyz, _ = cylinder(20)  # neighbour distances from 0.5 to 1.5 times their mean
    valid = np.ones(xyz.shape[:2], bool)
    assert left_out(xyz, valid, flatten(xyz, valid)) is None

    # The two sides of a hole put next to each other: the columns from 10 on lie 400 voxels further along.
    torn = xyz.copy()
    torn[:, 10:, 2] += 400.0
    assert left_out(torn, valid, flatten(torn, valid)) == "jump"

    # A grid that goes back over itself: rows advance, then come back from a turning row.
    def zigzag(turning_rows):
        row, col = np.meshgrid(np.arange(15), np.arange(15), indexing="ij")
        turn = np.asarray(turning_rows)[col]
        along = np.where(row <= turn, 20.0 * row, 20.0 * turn - 15.0 * (row - turn))
        return np.stack([20.0 * col, along, 4.0 * np.maximum(row - turn, 0)], axis=-1)

    block = np.ones((15, 15), bool)
    fold = zigzag([7] * 15)  # the same turning row in every column is a clean fold, which lies flat
    assert left_out(fold, block, flatten(fold, block)) is None
    ragged = zigzag([6, 8] * 7 + [6])  # a turning row that differs between columns does not
    assert left_out(ragged, block, flatten(ragged, block)) == "mirrored triangle"


def test_reflattened_patch_is_even_and_on_the_surface():
    xyz, _ = cylinder(28)
    patch = MeshPatch(xyz=xyz, valid=np.ones(xyz.shape[:2], bool), scale=(0.05, 0.05), origin=(40, 60))
    even = reflatten_patch(patch)
    assert even.scale == (0.05, 0.05) and even.valid.sum() > 400
    assert abs(even.origin[0] - 40) <= 2 and abs(even.origin[1] - 60) <= 2  # the incoming grid's frame

    def spacings(p: MeshPatch) -> np.ndarray:
        down = np.linalg.norm(p.xyz[1:] - p.xyz[:-1], axis=-1)[p.valid[1:] & p.valid[:-1]]
        right = np.linalg.norm(p.xyz[:, 1:] - p.xyz[:, :-1], axis=-1)[p.valid[:, 1:] & p.valid[:, :-1]]
        return np.concatenate([down, right]) / 20.0

    before, after = spacings(patch), spacings(even)
    assert np.percentile(before, 95) - np.percentile(before, 5) > 0.3
    assert np.percentile(after, 5) > 0.99 and np.percentile(after, 95) < 1.01
    radius = np.hypot(even.xyz[..., 0], even.xyz[..., 1])[even.valid]
    assert np.abs(radius - RADIUS).max() < 0.5  # voxels off the cylinder


def cylinder_patch(count: int = 28) -> MeshPatch:
    xyz, _ = cylinder(count)
    return MeshPatch(xyz=xyz, valid=np.ones(xyz.shape[:2], bool), scale=(0.05, 0.05))


@pytest.mark.parametrize("method", ["direct", "regrid"])
def test_pixel_points_lie_on_the_surface_one_step_apart(method):
    patch = cylinder_patch()
    points = pixel_points(patch, flatten(patch.xyz, patch.valid), origin=(60.0, 60.0), shape=(48, 64), step=2.0, method=method)
    assert points.xyz.shape == (48, 64, 3) and points.valid.all()
    xyz = points.xyz.astype(np.float64)
    assert np.abs(np.hypot(xyz[..., 0], xyz[..., 1]) - RADIUS).max() < 0.5  # voxels off the cylinder
    for axis in (0, 1):  # neighbouring pixels are one step apart on the sheet, in both directions
        apart = np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)
        assert np.abs(apart - 2.0).max() < 0.01
    radial = xyz[..., :2] / np.hypot(xyz[..., 0], xyz[..., 1])[..., None]
    assert np.abs((points.normals[..., :2] * radial).sum(axis=-1)).min() > 0.999
    assert np.abs(points.normals[..., 2]).max() < 0.03


def test_the_two_image_methods_agree_where_the_surface_is_smooth():
    patch = cylinder_patch()
    layout = flatten(patch.xyz, patch.valid)
    direct, regrid = (
        pixel_points(patch, layout, origin=(60.0, 60.0), shape=(64, 64), step=4.0, method=m) for m in ("direct", "regrid")
    )
    assert np.linalg.norm(direct.xyz - regrid.xyz, axis=-1).max() < 0.3  # voxels


def test_pixels_over_missing_vertices_have_no_point():
    patch = cylinder_patch()
    valid = patch.valid.copy()
    valid[12:16, 12:16] = False
    patch = patch.with_geometry(valid=valid)
    layout = flatten(patch.xyz, patch.valid)
    centre = layout.uv[11, 11] / 2 + layout.uv[16, 16] / 2  # the middle of the hole, in the layout
    filled = {}
    for method in ("direct", "regrid"):
        points = pixel_points(patch, layout, origin=tuple(centre - 100.0), shape=(100, 100), step=2.0, method=method)
        assert not points.valid[45:55, 45:55].any() and points.valid[:10].all()
        assert np.isnan(points.xyz[~points.valid]).all() and np.isfinite(points.xyz[points.valid]).all()
        filled[method] = int(points.valid.sum())
    # The even grid loses up to one of its cells around the hole; the patch's own vertices do not.
    assert filled["direct"] >= filled["regrid"]


def test_unknown_image_method_is_refused():
    patch = cylinder_patch(8)
    with pytest.raises(ValueError):
        pixel_points(patch, flatten(patch.xyz, patch.valid), origin=(0.0, 0.0), shape=(4, 4), method="other")


def even_cylinder(row_step: float, col_step: float, size: float = 900.0) -> MeshPatch:
    """The same piece of cylinder on a grid with the given spacing along its height and along its arc."""
    height, arc = np.meshgrid(np.arange(0.0, size, row_step), np.arange(0.0, size, col_step), indexing="ij")
    xyz = np.stack([RADIUS * np.cos(arc / RADIUS), RADIUS * np.sin(arc / RADIUS), height], axis=-1)
    return MeshPatch(xyz=xyz, valid=np.ones(xyz.shape[:2], bool), scale=(0.05, 0.05), origin=(7, 9))


def test_a_window_is_sized_by_its_image_whatever_the_grid_spacing():
    images, extents = [], []
    for row_step, col_step in ((20.0, 20.0), (14.0, 27.0)):  # the same surface point at the centre of both
        patch = even_cylinder(row_step, col_step)
        window = cut_window(patch, (450.0 / row_step, 450.0 / col_step), shape=(200, 240), step=1.0)
        assert left_out(window.patch.xyz, window.patch.valid, window.layout) is None
        points = pixel_points(window.patch, window.layout, origin=window.origin, shape=(200, 240))
        assert points.valid.all()
        images.append(points.xyz.astype(np.float64))
        flat = window.layout.uv.reshape(-1, 2)
        extents.append(flat.max(axis=0) - flat.min(axis=0))
        # Flattened: the image, and no more than the border kept for interpolation (three grid steps a side).
        assert (extents[-1] >= (199.0, 239.0)).all()
        assert (extents[-1] <= np.array([199.0, 239.0]) + 6.0 * np.array([row_step, col_step])).all()
        assert window.patch.origin[0] > 7 and window.patch.origin[1] > 9  # the piece's place in the source grid
    assert np.linalg.norm(images[0] - images[1], axis=-1).max() < 0.5  # voxels: the same image from both grids
    centre = images[0][99:101, 119:121].mean(axis=(0, 1))
    assert np.allclose(centre, [RADIUS * np.cos(1.5), RADIUS * np.sin(1.5), 450.0], atol=0.5)


def test_a_window_margin_adds_surface_and_a_window_may_reach_past_the_surface():
    patch = even_cylinder(20.0, 20.0)
    plain = cut_window(patch, (22.5, 22.5), shape=(200, 200))
    wide = cut_window(patch, (22.5, 22.5), shape=(200, 200), margin=100.0)
    assert wide.patch.shape[0] - plain.patch.shape[0] == 10 and wide.patch.shape[1] - plain.patch.shape[1] == 10
    images = [
        pixel_points(window.patch, window.layout, origin=window.origin, shape=(200, 200)) for window in (plain, wide)
    ]
    assert images[0].valid.all() and images[1].valid.all()
    assert np.linalg.norm(images[0].xyz - images[1].xyz, axis=-1).max() < 0.5  # voxels: the same image with either

    edge = cut_window(patch, (2.0, 22.5), shape=(200, 200))  # 40 voxels from the first row of the grid
    points = pixel_points(edge.patch, edge.layout, origin=edge.origin, shape=(200, 200))
    assert not points.valid[:55].any() and points.valid[65:].all()

    missing = patch.with_geometry(valid=np.zeros_like(patch.valid))
    with pytest.raises(ValueError):
        cut_window(missing, (22.5, 22.5), shape=(200, 200))



def test_an_image_drawn_on_the_grid_gives_every_cell_the_same_pixels():
    # A flat grid whose columns are 30 apart and whose rows are 12 apart: cells are far from square in 3D.
    row, col = np.meshgrid(np.arange(9), np.arange(11), indexing="ij")
    xyz = np.stack([col * 30.0, row * 12.0, np.full(row.shape, 7.0)], axis=-1)
    valid = np.ones((9, 11), bool)
    valid[4, 6] = False  # the four cells around it have no surface
    patch = MeshPatch(xyz=xyz, valid=valid, scale=(1 / 12, 1 / 30))

    points = grid_points(patch, (1, 2), cells=(6, 7), per_cell=8)
    assert points.xyz.shape == (48, 56, 3) and points.valid.shape == (48, 56)
    # Pixel (i, j) is the place (1 + (i + 0.5) / 8, 2 + (j + 0.5) / 8) of the grid, whatever the 3D distances.
    places_row, places_col = np.meshgrid(1 + (np.arange(48) + 0.5) / 8, 2 + (np.arange(56) + 0.5) / 8, indexing="ij")
    assert np.allclose(points.places[points.valid], np.stack([places_row, places_col], -1)[points.valid])
    expected = np.stack([places_col * 30.0, places_row * 12.0, np.full(places_row.shape, 7.0)], axis=-1)
    assert np.abs(points.xyz - expected)[points.valid].max() < 1e-3
    assert np.abs(np.abs(points.normals[points.valid]) - (0, 0, 1)).max() < 1e-4

    # A cell is one block of 8 x 8 pixels: it has its points or it has none.
    blocks = points.valid.reshape(6, 8, 7, 8)
    assert (blocks.all(axis=(1, 3)) | ~blocks.any(axis=(1, 3))).all()
    missing = np.zeros((6, 7), bool)
    missing[2:4, 3:5] = True  # cells (3..4, 5..6) of the grid, counted from cell (1, 2)
    assert np.array_equal(blocks.any(axis=(1, 3)), ~missing)
    assert np.isnan(points.xyz[~points.valid]).all() and np.isnan(points.places[~points.valid]).all()

    # Cells beyond the grid have no pixel points.
    beyond = grid_points(patch, (-1, 8), cells=(3, 4), per_cell=4)
    assert not beyond.valid[:4].any() and not beyond.valid[:, 8:].any() and beyond.valid[4:, :8].all()
