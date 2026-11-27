"""Flat layouts of surface windows, computed from their 3D points alone.

A surface reaches us as a grid of 3D points whose rows and columns are its flat
layout: the tracer's own, or one remade by ``flatboi``, possibly re-gridded
again. The same papyrus therefore comes in different layouts, each with its own
pattern of stretch. :func:`flatten` replaces whichever came in by a layout that
depends on the window's 3D shape only: 2D positions for the vertices that keep
every triangle of the surface as close to its true shape as possible, solved to
convergence on the window. :func:`pixel_points` then gives every pixel of a flat
image its 3D point, in one of two ways (:data:`IMAGE_METHODS`), and
:func:`reflatten_patch` returns the layout as an ordinary even grid.

The solve is as-rigid-as-possible flattening: it alternates fitting, per
triangle, the rotation nearest its current flat shape, and solving one linear
system (factorised once) for the positions that best match those rotated
triangles. Its penalty, the squared deviation of each triangle's map from a
rotation, agrees with the symmetric Dirichlet energy that ``flatboi``'s SLIM
minimises up to second order in the stretch; :attr:`FlatLayout.distortion`
reports the latter.

Scope: one window (hundreds to a few thousand vertices), not a segment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu
from vc_reader import tifxyz

from .geometry import INVALID_XYZ, MeshPatch


@dataclass(frozen=True, eq=False)
class FlatLayout:
    """The flat positions of a grid's vertices.

    ``uv`` is (rows, cols, 2) in voxels, NaN where ``ok`` is False (missing
    vertices, and pieces not connected to the largest one). ``distortion`` is the
    area-weighted mean symmetric Dirichlet energy above its minimum: 0 for a
    layout without any stretch, about ``4 * e**2`` for a stretch of ``e``.
    """

    uv: np.ndarray
    ok: np.ndarray
    distortion: float
    iterations: int
    converged: bool


def grid_triangles(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of the valid grid cells, as (faces (F, 3) of flat vertex indices, weights (F,)).

    Every cell with four valid corners gives four triangles, two per diagonal,
    each weighted one half: the layout does not depend on a choice of diagonal.
    """
    rows, cols = valid.shape
    index = np.arange(rows * cols).reshape(rows, cols)
    full = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a, b = index[:-1, :-1][full], index[:-1, 1:][full]  # a b
    c, d = index[1:, :-1][full], index[1:, 1:][full]  #    c d
    faces = np.concatenate([
        np.stack([a, b, d], axis=1), np.stack([a, d, c], axis=1),  # diagonal a-d
        np.stack([a, b, c], axis=1), np.stack([b, d, c], axis=1),  # diagonal b-c
    ])
    return faces, np.full(len(faces), 0.5)


def _largest_piece(faces: np.ndarray, count: int) -> np.ndarray:
    """Mask of the faces in the largest connected piece of the mesh."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    _, labels = csgraph.connected_components(graph, directed=False)
    used = labels[faces[:, 0]]
    return used == np.bincount(used).argmax()


def _rest_shapes(points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each triangle laid in its own plane: (inverse of its 2x2 edge matrix, its area)."""
    p0, p1, p2 = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    length = np.linalg.norm(e1, axis=1)
    x = (e1 * e2).sum(axis=1) / length
    y = np.linalg.norm(np.cross(e1, e2), axis=1) / length  # > 0: counter-clockwise
    # Edge matrix [[length, x], [0, y]] (columns are the edges); its inverse:
    inverse = np.zeros((len(faces), 2, 2))
    inverse[:, 0, 0] = 1.0 / length
    inverse[:, 0, 1] = -x / (length * y)
    inverse[:, 1, 1] = 1.0 / y
    return inverse, 0.5 * length * y


def _gradient_operator(faces: np.ndarray, inverse: np.ndarray, count: int) -> sparse.csr_matrix:
    """The (2F, N) matrix taking a value per vertex to its gradient in each triangle's own plane.

    Applied to the layout's two coordinates it gives every triangle's 2x2 map from
    its true shape to its flat one: ``jac[f, k, m] = (D @ uv)[2 * f + m, k]``.
    """
    face = np.arange(len(faces))
    rows, cols, values = [], [], []
    for m in (0, 1):
        row = 2 * face + m
        rows += [row, row, row]
        cols += [faces[:, 1], faces[:, 2], faces[:, 0]]
        values += [inverse[:, 0, m], inverse[:, 1, m], -(inverse[:, 0, m] + inverse[:, 1, m])]
    return sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * len(faces), count)
    )


def _jacobians(operator: sparse.csr_matrix, uv: np.ndarray) -> np.ndarray:
    return (operator @ uv).reshape(-1, 2, 2).transpose(0, 2, 1)  # (F, coordinate k, direction m)


def distortion_of(jac: np.ndarray, weight: np.ndarray) -> float:
    """Weighted mean symmetric Dirichlet energy above its minimum (inf with a flipped triangle)."""
    det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    if not (det > 1e-12).all():
        return float("inf")
    squared = (jac**2).sum(axis=(1, 2))
    return float((weight * (squared + squared / det**2 - 4.0)).sum() / weight.sum())


def rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation ``r`` and shift ``t`` that best map 2D ``source`` onto ``target``: ``source @ r.T + t``."""
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((target - target_mean).T @ (source - source_mean))
    if np.linalg.det(u @ vt) < 0:  # a rotation, never a mirror image
        u[:, -1] *= -1
    rotation = u @ vt
    return rotation, target_mean - source_mean @ rotation.T


def flatten(xyz: np.ndarray, valid: np.ndarray, *, tolerance: float = 1e-4, max_iterations: int = 2000) -> FlatLayout:
    """The least-distorted flat layout of a grid of 3D points.

    The solve starts from the grid's own layout (rows and columns at the grid's
    median spacing) and runs until no vertex moves by more than ``tolerance``
    voxels in an iteration, so the result is the surface's and no longer the
    incoming layout's. Position and rotation, which the penalty leaves free, are
    those of the best rigid fit to the incoming layout: the window stays where it
    was.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(xyz).all(axis=-1)
    rows, cols = valid.shape
    faces, weight = grid_triangles(valid)
    if len(faces) == 0:
        raise ValueError("the grid has no cell with four valid corners")
    keep = _largest_piece(faces, rows * cols)
    faces, weight = faces[keep], weight[keep]
    used = np.zeros(rows * cols, dtype=bool)
    used[faces.ravel()] = True
    compact = np.cumsum(used) - 1  # vertex index among the used ones
    faces = compact[faces]
    count = int(used.sum())
    points = xyz.reshape(-1, 3)[used]
    inverse, area = _rest_shapes(points, faces)
    weight = weight * area

    operator = _gradient_operator(faces, inverse, count)
    weighted = sparse.diags(np.repeat(weight, 2)) @ operator
    system = (operator.T @ weighted).tocsc()
    # The system leaves a shift of the whole layout free: a tiny diagonal term settles it.
    solve = splu(system + sparse.identity(count, format="csc") * (1e-9 * system.diagonal().mean())).solve
    back = weighted.T.tocsr()

    grid = np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij"), axis=-1).reshape(-1, 2)[used]
    # Solved with axes (col, row): the triangles are then counter-clockwise, as their true shapes are.
    start = grid[:, ::-1] * spacing_of(xyz, valid)
    uv, converged, iteration = start, False, 0
    for iteration in range(1, max_iterations + 1):
        jac = _jacobians(operator, uv)
        angle = np.arctan2(jac[:, 1, 0] - jac[:, 0, 1], jac[:, 0, 0] + jac[:, 1, 1])  # the nearest rotation
        cos, sin = np.cos(angle), np.sin(angle)
        target = np.stack([np.stack([cos, -sin], axis=1), np.stack([sin, cos], axis=1)], axis=1)  # (F, k, m)
        new = solve(back @ target.transpose(0, 2, 1).reshape(-1, 2))
        step = new - uv
        moved = float(np.abs(step - step.mean(axis=0)).max())
        uv = new
        if moved < tolerance:
            converged = True
            break
    rotation, shift = rigid_fit(uv, start)
    uv = uv @ rotation.T + shift
    out = np.full((rows * cols, 2), np.nan)
    out[used] = uv[:, ::-1]  # back to (row, col) axes, in voxels
    return FlatLayout(
        uv=out.reshape(rows, cols, 2), ok=used.reshape(rows, cols),
        distortion=distortion_of(_jacobians(operator, uv), weight), iterations=iteration, converged=converged,
    )


def spacing_of(xyz: np.ndarray, valid: np.ndarray) -> float:
    """Median 3D distance between neighbouring grid points."""
    xyz = np.asarray(xyz, dtype=np.float64)
    down = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)[valid[1:] & valid[:-1]]
    right = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[valid[:, 1:] & valid[:, :-1]]
    return float(np.median(np.concatenate([down, right])))


def left_out(xyz: np.ndarray, valid: np.ndarray, layout: FlatLayout, *, jump: float = 3.0) -> str | None:
    """Why a window is not used as a clean example, or ``None`` when it is.

    Two kinds of place cannot be shown as a flat image of one surface:

    * ``"mirrored triangle"``: :func:`flatten` could not lay the window flat
      without turning triangles over (``layout.distortion`` is infinite). Seen
      where a grid goes back and forth over itself.
    * ``"jump"``: two neighbouring grid points are more than ``jump`` times the
      window's median neighbour distance apart. Seen where re-gridding put the
      two sides of a hole in the traced surface next to each other.

    The second is measured relative to the window's own spacing, so it does not
    assume a grid step. Uneven spacing alone is not a reason: a tracer's own
    grid varies by about 2x around its median.
    """
    if not np.isfinite(layout.distortion):
        return "mirrored triangle"
    xyz = np.asarray(xyz, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    down = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)[valid[1:] & valid[:-1]]
    right = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[valid[:, 1:] & valid[:, :-1]]
    distances = np.concatenate([down, right])
    if distances.size and distances.max() > jump * np.median(distances):
        return "jump"
    return None


def _source_cells(
    layout: FlatLayout, rows: np.ndarray, cols: np.ndarray, *, refinements: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where flat positions (voxels) lie in the grid ``layout`` was solved for: fractional (rows, cols, inside).

    The layout gives flat positions at the vertices only. Between them it is
    interpolated like the vertices' 3D points are (``vc_reader``'s bicubic
    patches), so that a step in the layout is the same step on the interpolated
    surface, also where neighbouring cells differ in size. That map is read
    backwards here: a first guess, linear between the vertices' flat positions,
    then ``refinements`` Newton steps on the interpolated map.
    """
    ok = layout.ok
    vertex_rows, vertex_cols = np.nonzero(ok)
    lookup = LinearNDInterpolator(layout.uv[ok], np.stack([vertex_rows, vertex_cols], axis=1).astype(np.float64))
    target = np.stack([np.asarray(rows, np.float64), np.asarray(cols, np.float64)], axis=-1)
    guess = lookup(target.reshape(-1, 2)).reshape(target.shape)
    inside = np.isfinite(guess).all(axis=-1)
    cell_rows, cell_cols = (np.where(inside, guess[..., k], 0.0) for k in (0, 1))

    flat_xyz = np.concatenate([layout.uv, np.zeros(ok.shape + (1,))], axis=-1)
    flat = tifxyz.Surface(
        np.where(ok[..., None], flat_xyz, INVALID_XYZ).astype(np.float32), mask=ok.astype(np.uint8), scale=(1.0, 1.0)
    )
    for _ in range(refinements):
        at, found, per_col, per_row = flat.points_at(
            cell_rows.astype(np.float32), cell_cols.astype(np.float32), tangents=True
        )
        miss = target - np.asarray(at, np.float64)[..., :2]
        per_row, per_col = np.asarray(per_row, np.float64), np.asarray(per_col, np.float64)
        det = per_row[..., 0] * per_col[..., 1] - per_col[..., 0] * per_row[..., 1]
        usable = inside & np.asarray(found, dtype=bool) & (np.abs(det) > 1e-9)
        det = np.where(usable, det, 1.0)
        cell_rows = cell_rows + np.where(usable, (per_col[..., 1] * miss[..., 0] - per_col[..., 0] * miss[..., 1]) / det, 0.0)
        cell_cols = cell_cols + np.where(usable, (per_row[..., 0] * miss[..., 1] - per_row[..., 1] * miss[..., 0]) / det, 0.0)
    return cell_rows.astype(np.float32), cell_cols.astype(np.float32), inside


def _regrid(patch: MeshPatch, layout: FlatLayout, spacing: float) -> tuple[MeshPatch, tuple[int, int]]:
    """``patch`` on an even grid of ``layout``, and the flat position, in new cells, of its first vertex."""
    uv = layout.uv[layout.ok] / spacing  # the layout is in voxels: in cells of the new grid
    low, high = np.floor(uv.min(axis=0)).astype(int), np.ceil(uv.max(axis=0)).astype(int)
    new_rows, new_cols = np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1), indexing="ij")
    src_rows, src_cols, inside = _source_cells(layout, new_rows * spacing, new_cols * spacing)
    points, found = patch.surface().points_at(src_rows, src_cols)[:2]
    scale = (1.0 / spacing, 1.0 / spacing)
    origin = (patch.origin[0] + int(low[0]), patch.origin[1] + int(low[1]))
    even = MeshPatch(
        xyz=np.asarray(points, np.float32), valid=np.asarray(found, dtype=bool) & inside, scale=scale, origin=origin,
        source=patch.source,
    )
    return even, (int(low[0]), int(low[1]))


def reflatten_patch(patch: MeshPatch, *, spacing: float | None = None, layout: FlatLayout | None = None) -> MeshPatch:
    """``patch`` on an even grid of its own flat layout.

    The new vertices are ``spacing`` voxels apart in the layout (the patch's
    nominal spacing, ``1 / scale``, by default) and lie on the patch's
    interpolated surface. The layout is fitted rigidly to the incoming grid, so
    the new patch covers about the same cells as the old one and has the same
    ``origin`` frame.
    """
    layout = layout or flatten(patch.xyz, patch.valid)
    return _regrid(patch, layout, 1.0 / patch.scale[0] if spacing is None else float(spacing))[0]


IMAGE_METHODS = ("direct", "regrid")


@dataclass(frozen=True, eq=False)
class PixelPoints:
    """Where every pixel of a flat image lies in the scan.

    ``xyz`` and ``normals`` are (rows, cols, 3) float32 in the patch's
    coordinates, NaN where ``valid`` (rows, cols) is False: there the patch has no
    point. :meth:`Renderer.render_points` reads the CT at them.

    ``places`` is (rows, cols, 2): the fractional (row, col) of every pixel in the
    patch's grid, NaN where ``valid`` is False. It says which grid cell a pixel
    shows, so a mask over the cells can be carried to the pixels. The ``"regrid"``
    method of :func:`pixel_points` does not give it.
    """

    xyz: np.ndarray
    normals: np.ndarray
    valid: np.ndarray
    places: np.ndarray | None = None


def pixel_points(
    patch: MeshPatch,
    layout: FlatLayout,
    *,
    origin: tuple[float, float],
    shape: tuple[int, int],
    step: float = 1.0,
    method: str = "direct",
    spacing: float | None = None,
) -> PixelPoints:
    """The 3D point and surface normal of every pixel of a flat image of ``patch``.

    Pixel ``(i, j)`` shows flat position ``(origin[0] + i * step, origin[1] + j * step)``
    of ``layout``, in voxels. The two methods differ in how a pixel gets its point:

    * ``"direct"``: the pixel's place among the patch's own vertices is found
      through the layout, and its point is interpolated from those vertices. The
      patch's points are interpolated once.
    * ``"regrid"``: the patch is first put on an even grid of the layout
      (``spacing`` voxels between vertices, the patch's nominal spacing by
      default, as :func:`reflatten_patch`), and the pixel's point is interpolated
      from that grid. The patch's points are interpolated twice; this is what
      rendering a re-flattened patch gives.
    """
    if method not in IMAGE_METHODS:
        raise ValueError(f"method must be one of {IMAGE_METHODS}, got {method!r}")
    rows, cols = np.meshgrid(
        origin[0] + np.arange(shape[0]) * float(step), origin[1] + np.arange(shape[1]) * float(step), indexing="ij"
    )
    if method == "direct":
        cell_rows, cell_cols, inside = _source_cells(layout, rows, cols)
        table = patch
    else:
        spacing = 1.0 / patch.scale[0] if spacing is None else float(spacing)
        table, low = _regrid(patch, layout, spacing)
        cell_rows = (rows / spacing - low[0]).astype(np.float32)
        cell_cols = (cols / spacing - low[1]).astype(np.float32)
        inside = np.ones(rows.shape, dtype=bool)
    xyz, found, normals = table.surface().points_at(cell_rows, cell_cols, normals=True)
    valid = np.asarray(found, dtype=bool) & inside
    blank = lambda values: np.where(valid[..., None], np.asarray(values, np.float32), np.float32(np.nan))
    places = blank(np.stack([cell_rows, cell_cols], axis=-1)) if method == "direct" else None
    return PixelPoints(xyz=blank(xyz), normals=blank(normals), valid=valid, places=places)


def grid_points(patch: MeshPatch, corner: tuple[int, int], *, cells: tuple[int, int], per_cell: int) -> PixelPoints:
    """The 3D point and normal of every pixel of an image drawn on the grid itself: every cell gets the same pixels.

    The image shows ``cells`` (rows, cols) grid cells starting at cell ``corner``,
    each as a block of ``per_cell`` x ``per_cell`` pixels: pixel ``(i, j)`` is the
    place ``(corner[0] + (i + 0.5) / per_cell, corner[1] + (j + 0.5) / per_cell)``
    of the grid. No layout is involved, so a cell is always the same block of
    pixels whatever the distances between its vertices; what changes with those
    distances is the scale at which the cell's surface is drawn. Pixels of cells
    without four vertices, or beyond the grid, have no point.
    """
    rows, cols = np.meshgrid(
        corner[0] + (np.arange(cells[0] * per_cell) + 0.5) / per_cell,
        corner[1] + (np.arange(cells[1] * per_cell) + 0.5) / per_cell,
        indexing="ij",
    )
    inside = (rows >= 0) & (rows <= patch.shape[0] - 1) & (cols >= 0) & (cols <= patch.shape[1] - 1)
    ask = lambda values: np.where(inside, values, 0.0).astype(np.float32)
    xyz, found, normals = patch.surface().points_at(ask(rows), ask(cols), normals=True)
    valid = np.asarray(found, dtype=bool) & inside
    blank = lambda values: np.where(valid[..., None], np.asarray(values, np.float32), np.float32(np.nan))
    return PixelPoints(xyz=blank(xyz), normals=blank(normals), valid=valid, places=blank(np.stack([rows, cols], axis=-1)))


@dataclass(frozen=True, eq=False)
class Window:
    """One sample's piece of a surface: the vertices flattened together, and where the image lies among them.

    ``patch`` holds the vertices, ``layout`` their flat positions and ``origin``
    the flat position of the image's pixel (0, 0): :func:`pixel_points` takes all
    three, :func:`left_out` the first two.
    """

    patch: MeshPatch
    layout: FlatLayout
    origin: tuple[float, float]


_EDGE = 2  # grid rows and columns kept around the image, for interpolating at its border


def _flat_at(layout: FlatLayout, row: float, col: float) -> np.ndarray:
    """The flat position of a fractional (row, col) place: linear between the four vertices around it.

    A vertex the place gives no weight to is not needed: a place on a vertex needs that vertex alone.
    """
    top = int(np.clip(np.floor(row), 0, layout.uv.shape[0] - 2))
    left = int(np.clip(np.floor(col), 0, layout.uv.shape[1] - 2))
    down, right = row - top, col - left
    needed = np.array([[(1 - down) * (1 - right), (1 - down) * right], [down * (1 - right), down * right]]) != 0
    if not layout.ok[top : top + 2, left : left + 2][needed].all():
        raise ValueError("the window's centre has no surface")
    corners = np.where(needed[..., None], layout.uv[top : top + 2, left : left + 2], 0.0)
    return (corners[0, 0] * (1 - right) + corners[0, 1] * right) * (1 - down) + (
        corners[1, 0] * (1 - right) + corners[1, 1] * right
    ) * down


def cut_window(
    patch: MeshPatch, center: tuple[float, float], *, shape: tuple[int, int], step: float = 1.0, margin: float = 0.0
) -> Window:
    """The piece of ``patch`` that an image of ``shape`` pixels centred on ``center`` shows, flattened on its own.

    ``center`` is a (row, col) place in ``patch``'s grid and may be fractional.
    The piece is sized by the image, in voxels along the surface (``shape * step``),
    not by a number of vertices: a layout depends on how much surface is flattened
    together, so every sample to be compared or mixed must flatten the same amount
    whatever the spacing of its grid. The vertices taken are the smallest block of
    grid rows and columns that covers the image, plus ``_EDGE`` around it for the
    interpolation. Where the surface ends inside the image, the pixels beyond it
    get no point.

    ``margin`` adds that many voxels of surface on every side to what is
    flattened. The default is none: on real segments no margin was found to make
    the image's layout settle, and a margin costs time.
    """
    half = (np.asarray(shape, dtype=np.float64) - 1.0) * float(step) / 2.0 + float(margin)
    rows, cols = patch.shape
    row, col = int(np.floor(center[0])), int(np.floor(center[1]))
    near_r, near_c = slice(max(row - 8, 0), row + 10), slice(max(col - 8, 0), col + 10)
    if patch.valid[near_r, near_c].sum() < 4:
        raise ValueError("the window's centre has no surface")
    spacing = spacing_of(patch.xyz[near_r, near_c], patch.valid[near_r, near_c])
    reach = 1.5  # a first block generous enough for grids up to that much finer than their median spacing
    while True:
        count = np.ceil(reach * half / spacing).astype(int) + _EDGE + 1
        r0, r1 = max(row - count[0], 0), min(row + count[0] + 2, rows)
        c0, c1 = max(col - count[1], 0), min(col + count[1] + 2, cols)
        layout = flatten(patch.xyz[r0:r1, c0:c1], patch.valid[r0:r1, c0:c1])
        shown = layout.ok & (np.abs(layout.uv - _flat_at(layout, center[0] - r0, center[1] - c0)) <= half).all(axis=-1)
        if not shown.any():
            raise ValueError("the window's centre has no surface")
        shown_rows, shown_cols = np.nonzero(shown)
        low = (shown_rows.min() - _EDGE, shown_cols.min() - _EDGE)
        high = (shown_rows.max() + _EDGE + 1, shown_cols.max() + _EDGE + 1)
        # Large enough when the block holds everything shown, or the grid itself ends there.
        if (
            (low[0] >= 0 or r0 == 0)
            and (low[1] >= 0 or c0 == 0)
            and (high[0] <= r1 - r0 or r1 == rows)
            and (high[1] <= c1 - c0 or c1 == cols)
        ):
            break
        reach *= 2.0
    r0, r1 = r0 + max(low[0], 0), min(r0 + high[0], r1)
    c0, c1 = c0 + max(low[1], 0), min(c0 + high[1], c1)
    piece = MeshPatch(
        xyz=patch.xyz[r0:r1, c0:c1], valid=patch.valid[r0:r1, c0:c1], scale=patch.scale,
        origin=(patch.origin[0] + r0, patch.origin[1] + c0), source=patch.source,
    )
    layout = flatten(piece.xyz, piece.valid)
    middle = _flat_at(layout, center[0] - r0, center[1] - c0)
    origin = middle - (np.asarray(shape, dtype=np.float64) - 1.0) * float(step) / 2.0
    return Window(patch=piece, layout=layout, origin=(float(origin[0]), float(origin[1])))
