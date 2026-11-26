"""Mesh patches: an editable copy of part of a surface's stored vertex grid.

Corruptions edit geometry at the resolution it is stored and traced at (the tifxyz
vertex lattice), not at render resolution. A :class:`MeshPatch` is a sub-grid of
the stored lattice with its offset in the source grid, so a render of the patch
and a render of the source surface share one pixel frame. Its arrays are
read-only; edits return new patches, so an original is never modified.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from vc_reader import tifxyz

from .data import Region

INVALID_XYZ = -1.0  # tifxyz's marker for a missing vertex


def _frozen(array: np.ndarray, dtype) -> np.ndarray:
    out = np.array(array, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class MeshPatch:
    """A sub-grid of stored vertices.

    ``xyz`` is (rows, cols, 3) XYZ in level-0 volume voxels; entries where
    ``valid`` is False are meaningless. ``origin`` is the (row, col) of the patch's
    first vertex in the source surface's stored grid, and ``scale`` is the
    source's stored cells per full-resolution pixel.
    """

    xyz: np.ndarray
    valid: np.ndarray
    scale: tuple[float, float]
    origin: tuple[int, int] = (0, 0)
    source: str = ""

    def __post_init__(self) -> None:
        xyz = _frozen(self.xyz, np.float32)
        valid = _frozen(self.valid, bool)
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"xyz must be (rows, cols, 3), got {xyz.shape}")
        if valid.shape != xyz.shape[:2]:
            raise ValueError(f"valid {valid.shape} does not match xyz {xyz.shape[:2]}")
        valid = _frozen(valid & np.isfinite(xyz).all(axis=-1), bool)
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "scale", (float(self.scale[0]), float(self.scale[1])))
        object.__setattr__(self, "origin", (int(self.origin[0]), int(self.origin[1])))

    @property
    def shape(self) -> tuple[int, int]:
        return self.xyz.shape[:2]

    def with_geometry(self, xyz: np.ndarray | None = None, valid: np.ndarray | None = None) -> "MeshPatch":
        """A new patch on the same grid with replaced vertices and/or validity."""
        return replace(
            self,
            xyz=self.xyz if xyz is None else xyz,
            valid=self.valid if valid is None else valid,
        )

    def surface(self) -> tifxyz.Surface:
        """The patch as a ``vc_reader`` surface (patch-local grid indices)."""
        xyz = np.where(self.valid[..., None], self.xyz, INVALID_XYZ).astype(np.float32)
        return tifxyz.Surface(xyz, mask=self.valid.astype(np.uint8), scale=self.scale)

    def vertex_normals(self) -> np.ndarray:
        """Unit surface normals at the vertices (vc_reader's bicubic patch normals).

        Zero where no surface patch touches the vertex.
        """
        rows, cols = np.meshgrid(
            np.arange(self.shape[0], dtype=np.float32),
            np.arange(self.shape[1], dtype=np.float32),
            indexing="ij",
        )
        _, ok, normals = self.surface().points_at(rows, cols, normals=True)
        normals = np.asarray(normals, dtype=np.float32)
        ok = np.asarray(ok, dtype=bool) & np.isfinite(normals).all(axis=-1) & self.valid
        return np.where(ok[..., None], normals, 0.0).astype(np.float32)

    def pixel_coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Full-resolution pixel (row, col) of every vertex, in the source frame."""
        sy, sx = self.scale
        rows = (np.arange(self.shape[0], dtype=np.float64) + self.origin[0]) / sy
        cols = (np.arange(self.shape[1], dtype=np.float64) + self.origin[1]) / sx
        return np.meshgrid(rows, cols, indexing="ij")

    def contains(self, region: Region) -> bool:
        """Whether ``region`` lies inside the patch's stored extent."""
        r0, c0, r1, c1 = region.stored_bounds(self.scale)
        return (
            r0 >= self.origin[0] and c0 >= self.origin[1]
            and r1 <= self.origin[0] + self.shape[0] - 1 and c1 <= self.origin[1] + self.shape[1] - 1
        )


def extract_patch(surface: tifxyz.Surface, region: Region, *, margin_cells: int = 3, source: str = "") -> MeshPatch:
    """The stored vertices covering ``region`` plus ``margin_cells`` on each side.

    The margin keeps bicubic interpolation inside the region identical to the
    source surface's, and gives corruptions room to blend out.
    """
    rows, cols = surface.shape
    r0, c0, r1, c1 = region.stored_bounds(surface.scale)
    row0 = max(0, int(np.floor(r0)) - margin_cells)
    col0 = max(0, int(np.floor(c0)) - margin_cells)
    row1 = min(rows, int(np.ceil(r1)) + margin_cells + 1)
    col1 = min(cols, int(np.ceil(c1)) + margin_cells + 1)
    if row1 <= row0 or col1 <= col0:
        raise ValueError(f"region {region} lies outside the surface grid {rows}x{cols}")
    xyz = np.asarray(surface.xyz)[row0:row1, col0:col1]
    valid = np.asarray(surface.valid)[row0:row1, col0:col1]
    return MeshPatch(xyz=xyz, valid=valid, scale=surface.scale, origin=(row0, col0), source=source)


def patch_from_surface(surface: tifxyz.Surface, *, source: str = "") -> MeshPatch:
    """The whole stored grid as one patch."""
    return MeshPatch(xyz=np.asarray(surface.xyz), valid=np.asarray(surface.valid), scale=surface.scale, source=source)
