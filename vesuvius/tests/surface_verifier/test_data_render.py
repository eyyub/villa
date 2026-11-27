"""Loading, patches and rendering against a synthetic volume whose values are known in closed form.

The volume is ``v[z, y, x] = 2 x + 10`` (linear, so trilinear sampling and mean
pyramids reproduce it exactly away from the borders) and the surface is the plane
``x = 30`` with stored vertices every 4 voxels: full-resolution pixel (r, c) lies
at z = 8 + r, y = 8 + c, and its normal is +x. A render at normal offset ``o``
therefore reads ``2 (30 + o) + 10`` everywhere.
"""

from __future__ import annotations

import numpy as np
import pytest
from vc_reader import tifxyz
from vc_reader.reader import create_group, open_group, ome_multiscales, write_pyramid

from vesuvius.surface_verifier import (
    DisplayWindow,
    MeshPatch,
    Region,
    Renderer,
    RenderSettings,
    extract_patch,
    localize,
    open_local_segment,
    parse_offsets,
    patch_from_surface,
)
from vesuvius.surface_verifier.data import OPEN_DATA_HTTP_ROOT

PLANE_X = 30.0
SPACING = 4.0  # voxels between stored vertices
ORIGIN = 8.0
GRID = 13  # stored vertices per side: covers 8..56


def expected(offset: float, x: float = PLANE_X) -> float:
    return 2.0 * (x + offset) + 10.0


@pytest.fixture(scope="module")
def volume_path(tmp_path_factory):
    root = tmp_path_factory.mktemp("vol") / "volume.zarr"
    x = np.arange(64, dtype=np.float32)
    data = np.broadcast_to((2 * x + 10).astype(np.uint8), (64, 64, 64)).copy()
    group = create_group(root, attrs={"multiscales": [ome_multiscales(levels=2)]})
    group.create_array("0", shape=data.shape, chunks=(16, 16, 16), dtype=np.uint8)[:] = data
    write_pyramid(root, 2)
    return str(root)


def plane_xyz(x: float = PLANE_X) -> np.ndarray:
    rows, cols = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing="ij")
    return np.stack(
        [np.full(rows.shape, x), ORIGIN + SPACING * cols, ORIGIN + SPACING * rows], axis=-1
    ).astype(np.float32)


@pytest.fixture(scope="module")
def surface():
    return tifxyz.Surface(plane_xyz(), scale=(1 / SPACING, 1 / SPACING))


@pytest.fixture(scope="module")
def volume(volume_path):
    group = open_group(volume_path)
    yield group
    group.close()


def test_parse_offsets():
    assert parse_offsets("-4:4:2") == (-4.0, -2.0, 0.0, 2.0, 4.0)
    assert parse_offsets("-1,0,2.5") == (-1.0, 0.0, 2.5)
    assert parse_offsets("0:1:0.5") == (0.0, 0.5, 1.0)
    with pytest.raises(ValueError):
        parse_offsets("0:4:0")


def test_region_conversions():
    region = Region.parse("8,12,16,20")
    assert region.bounds == (8, 12, 24, 32)
    assert region.stored_bounds((0.25, 0.5)) == (2.0, 6.0, 6.0, 16.0)
    assert Region.centered(10, 10, 4, 6).bounds == (8, 7, 12, 13)
    with pytest.raises(ValueError):
        Region(0, 0, 0, 5)


def test_render_layers_follow_the_normal(volume, surface):
    offsets = (-4.0, 0.0, 3.0)
    renderer = Renderer(volume, RenderSettings(offsets=offsets, level=0))
    result = renderer.render(surface, Region(4, 4, 32, 40))
    assert result.values.shape == (3, 32, 40)
    assert result.valid.all()
    for layer, offset in zip(result.values, offsets):
        np.testing.assert_allclose(layer, expected(offset), atol=1e-3)


def test_render_pixel_frame_and_surface_extent(volume, surface):
    # The grid spans pixels 0..48; pixels beyond its last vertex have no surface.
    renderer = Renderer(volume, RenderSettings(level=0))
    result = renderer.render(surface, Region(40, 40, 16, 16))
    valid = result.valid
    assert valid[:8, :8].all()
    assert not valid[9:, :].any() and not valid[:, 9:].any()


def test_auto_level_from_step(volume, surface):
    renderer = Renderer(volume, RenderSettings(offsets=(0.0, 2.0)))
    assert [renderer.level_for_step(s) for s in (0.5, 1, 1.9, 2, 3.9, 4, 64)] == [0, 0, 0, 1, 1, 2, 2]
    coarse = renderer.render(surface, Region(8, 8, 32, 32), step=2.0)
    assert coarse.level == 1 and coarse.values.shape == (2, 16, 16)
    np.testing.assert_allclose(coarse.values[0], expected(0.0), atol=1e-3)
    np.testing.assert_allclose(coarse.values[1], expected(2.0), atol=1e-3)


def test_patch_renders_like_its_source(volume, surface):
    region = Region(10, 6, 20, 24)
    patch = extract_patch(surface, region, margin_cells=3)
    assert patch.contains(region)
    renderer = Renderer(volume, RenderSettings(offsets=(-2.0, 0.0, 2.0), level=0))
    a = renderer.render(surface, region).values
    b = renderer.render(patch, region).values
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_patch_is_immutable_and_edits_are_copies(surface):
    patch = patch_from_surface(surface)
    with pytest.raises(ValueError):
        patch.xyz[0, 0, 0] = 1.0
    with pytest.raises(ValueError):
        patch.valid[0, 0] = False
    moved = patch.with_geometry(xyz=patch.xyz + np.float32(1.0))
    np.testing.assert_array_equal(patch.xyz, plane_xyz())
    np.testing.assert_array_equal(moved.xyz, plane_xyz() + 1.0)
    assert moved.origin == patch.origin and moved.scale == patch.scale


def test_patch_validity_includes_nonfinite_vertices(surface):
    xyz = plane_xyz()
    xyz[2, 3] = np.nan
    patch = MeshPatch(xyz=xyz, valid=np.ones(xyz.shape[:2], bool), scale=surface.scale)
    assert not patch.valid[2, 3] and patch.valid.sum() == GRID * GRID - 1


def test_vertex_normals_and_pixel_coords(surface):
    patch = extract_patch(surface, Region(8, 8, 16, 16), margin_cells=1)
    normals = patch.vertex_normals()
    np.testing.assert_allclose(normals[..., 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(normals[..., 1:], 0.0, atol=1e-5)
    rows, cols = patch.pixel_coords()
    # Pixel (r, c) is at z = 8 + r, y = 8 + c.
    np.testing.assert_allclose(patch.xyz[..., 2], ORIGIN + rows)
    np.testing.assert_allclose(patch.xyz[..., 1], ORIGIN + cols)


def test_prepared_points_are_read_like_a_rendered_surface(volume, surface):
    renderer = Renderer(volume, RenderSettings(offsets=(-4.0, 0.0, 3.0), level=0))
    rendered = renderer.render(surface, Region(4, 6, 24, 32))
    rows, cols = np.meshgrid((4 + np.arange(24)) / SPACING, (6 + np.arange(32)) / SPACING, indexing="ij")
    xyz, _, normals = surface.points_at(rows.astype(np.float32), cols.astype(np.float32), normals=True)
    np.testing.assert_allclose(renderer.render_points(xyz, normals), rendered.values, atol=1e-4)
    xyz = np.array(xyz)
    xyz[3, 5] = np.nan  # a pixel without a point
    values = renderer.render_points(xyz, normals)
    assert np.isnan(values[:, 3, 5]).all() and np.isfinite(values).sum() == values.size - 3


def test_invalid_vertices_leave_holes(volume):
    xyz = plane_xyz()
    valid = np.ones(xyz.shape[:2], bool)
    valid[6, 6] = False
    patch = MeshPatch(xyz=xyz, valid=valid, scale=(1 / SPACING, 1 / SPACING))
    result = Renderer(volume, RenderSettings(level=0)).render(patch, Region(0, 0, 48, 48))
    # The four cells around vertex (6, 6) are pixels 20..28 on both axes.
    assert not result.valid[21:28, 21:28].any()
    assert result.valid[:19, :].all() and result.valid[29:, :].all()


def test_tiles_reassemble_the_full_render(volume, surface):
    renderer = Renderer(volume, RenderSettings(offsets=(0.0, 1.0), level=0))
    region = Region(3, 5, 37, 29)
    full = renderer.render(surface, region).values
    out = np.full_like(full, np.nan)
    for (r, c), tile in renderer.iter_tiles(surface, region, tile=10):
        assert tile.values.shape[1] <= 10 and tile.values.shape[2] <= 10
        out[:, r:r + tile.values.shape[1], c:c + tile.values.shape[2]] = tile.values
    np.testing.assert_allclose(out, full, atol=1e-4, equal_nan=True)


def test_display_window_is_fixed():
    values = np.array([[np.nan, 0.0], [50.0, 100.0]], dtype=np.float32)
    window = DisplayWindow.from_values(values, percentiles=(0, 100))
    assert (window.low, window.high) == (0.0, 100.0)
    np.testing.assert_array_equal(window.to_uint8(values), [[0, 0], [128, 255]])
    np.testing.assert_array_equal(window.to_uint8(values * 2), [[0, 0], [255, 255]])


def test_open_local_segment(tmp_path, volume_path):
    surface_dir = tmp_path / "plane.tifxyz"
    tifxyz.write(surface_dir, tifxyz.Surface(plane_xyz(), scale=(1 / SPACING, 1 / SPACING)))
    with open_local_segment(surface_dir, volume_path) as segment:
        # vc_render_tifxyz's extent: stored rows / scale (the last 4 pixels have no surface).
        assert segment.full_shape == (52, 52)
        assert segment.valid_bounding_region().bounds == (0, 0, 52, 52)
        result = Renderer(segment.volume, RenderSettings(offsets=(1.0,))).render(segment.surface, Region(0, 0, 40, 40))
        np.testing.assert_allclose(result.values[0], expected(1.0), atol=1e-3)


def test_open_local_segment_applies_the_registration_affine(tmp_path, volume_path):
    surface_dir = tmp_path / "plane.tifxyz"
    tifxyz.write(surface_dir, tifxyz.Surface(plane_xyz(), scale=(1 / SPACING, 1 / SPACING)))
    shift_x = ((1, 0, 0, 5.0), (0, 1, 0, 0), (0, 0, 1, 0))
    with open_local_segment(surface_dir, volume_path, xyz_to_volume=shift_x) as segment:
        np.testing.assert_allclose(np.asarray(segment.surface.xyz)[..., 0], PLANE_X + 5.0)
        result = Renderer(segment.volume, RenderSettings(level=0)).render(segment.surface, Region(0, 0, 40, 40))
        np.testing.assert_allclose(result.values[0], expected(0.0, PLANE_X + 5.0), atol=1e-3)


def test_localize(tmp_path):
    key = "PHerc0001/volumes/v.zarr/"
    (tmp_path / key).mkdir(parents=True)
    assert localize(OPEN_DATA_HTTP_ROOT + key, tmp_path) == str(tmp_path / key)
    assert localize(OPEN_DATA_HTTP_ROOT + "absent/", tmp_path) == OPEN_DATA_HTTP_ROOT + "absent/"
    assert localize("/elsewhere", tmp_path) == "/elsewhere"
    assert localize(OPEN_DATA_HTTP_ROOT + key, None) == OPEN_DATA_HTTP_ROOT + key
