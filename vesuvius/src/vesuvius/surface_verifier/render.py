"""Render CT layers along a segment surface: the flattened image and its depth stack.

All sampling goes through ``vc_reader.grid.sample_grid``: positions and normals come
from the surface's bicubic patches and CT is interpolated trilinearly along the
normal, at the requested offsets. A :class:`Renderer` holds the settings, so every
geometry rendered with it (an original surface, an edited patch of it) is sampled
identically, in the same pixel frame.

Pixel frame: output pixel ``(i, j)`` of a render of ``region`` at ``step`` sits at
full-resolution surface pixel ``(region.row + i * step, region.col + j * step)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from vc_reader import grid, tifxyz
from vc_reader.reader import ZarrGroup

from .data import Region
from .geometry import MeshPatch

Geometry = tifxyz.Surface | MeshPatch


def parse_offsets(text: str) -> tuple[float, ...]:
    """``"-8:8:2"`` (inclusive range) or ``"-4,0,4"``; offsets in level-0 voxels along the normal."""
    text = text.strip()
    if ":" in text:
        parts = [float(v) for v in text.split(":")]
        if len(parts) != 3 or parts[2] <= 0:
            raise ValueError(f"offset range must be 'start:stop:step' with step > 0, got {text!r}")
        start, stop, step = parts
        count = int(math.floor((stop - start) / step + 1e-6)) + 1
        if count <= 0:
            raise ValueError(f"empty offset range {text!r}")
        return tuple(float(start + i * step) for i in range(count))
    return tuple(float(v) for v in text.split(","))


@dataclass(frozen=True)
class RenderSettings:
    """How CT is sampled along a surface.

    ``offsets`` are signed distances along the unit surface normal, in level-0
    voxels; each gives one output layer. ``level`` fixes the pyramid level, or
    ``None`` picks the finest level no finer than the render step.
    """

    offsets: tuple[float, ...] = (0.0,)
    level: int | None = None
    interpolation: str = "bicubic"  # surface patches: "bicubic" or "linear"
    order: int = 1  # CT sampling: 0 nearest, 1 trilinear

    def __post_init__(self) -> None:
        offsets = tuple(float(v) for v in self.offsets)
        if not offsets:
            raise ValueError("at least one offset is required")
        object.__setattr__(self, "offsets", offsets)
        if self.interpolation not in ("bicubic", "linear"):
            raise ValueError(f"interpolation must be 'bicubic' or 'linear', got {self.interpolation!r}")
        if self.order not in (0, 1):
            raise ValueError(f"order must be 0 or 1, got {self.order!r}")


@dataclass(frozen=True)
class RenderResult:
    """``values`` is (layers, rows, cols) float32 raw CT, NaN where the surface has no point."""

    values: np.ndarray
    region: Region
    step: float
    offsets: tuple[float, ...]
    level: int

    @property
    def valid(self) -> np.ndarray:
        """(rows, cols) True where the surface has a point (any layer sampled)."""
        return np.isfinite(self.values).any(axis=0)


def as_surface(geometry: Geometry) -> tuple[tifxyz.Surface, tuple[int, int]]:
    """The tifxyz surface of a geometry and the stored-grid ``(row, col)`` of its first vertex."""
    if isinstance(geometry, MeshPatch):
        return geometry.surface(), geometry.origin
    return geometry, (0, 0)


def output_shape(region: Region, step: float) -> tuple[int, int]:
    """Rows and columns of a render of ``region`` at ``step``."""
    return max(1, int(math.ceil(region.height / step - 1e-9))), max(1, int(math.ceil(region.width / step - 1e-9)))


def surface_raster(
    surface: tifxyz.Surface, origin: tuple[int, int], region: Region, step: float
) -> tuple[float, float, float, float, int, int]:
    """The ``vc_reader.grid`` raster that draws ``region`` at ``step`` in the pixel frame.

    ``origin`` is the stored-grid position of the surface's first vertex in its
    source grid (non-zero for a patch), so a patch draws in its source's frame.
    """
    sy, sx = surface.scale
    rows, cols = output_shape(region, step)
    return (region.col * sx - origin[1], region.row * sy - origin[0], step * sx, step * sy, cols, rows)


class Renderer:
    """Samples a CT pyramid along surfaces with fixed :class:`RenderSettings`."""

    def __init__(self, volume: ZarrGroup, settings: RenderSettings | None = None) -> None:
        self.volume = volume
        self.settings = settings or RenderSettings()
        self._levels: dict[int, object] = {}
        self.num_levels = len(volume.levels)
        if self.settings.level is not None and not 0 <= self.settings.level < self.num_levels:
            raise ValueError(f"level {self.settings.level} outside the volume's {self.num_levels} levels")

    def level_for_step(self, step: float) -> int:
        """The pyramid level used at ``step`` full-resolution pixels per output pixel."""
        if self.settings.level is not None:
            return self.settings.level
        if step <= 1.0:
            return 0
        return min(self.num_levels - 1, int(math.floor(math.log2(step) + 1e-9)))

    def _grid_level(self, level: int):
        if level not in self._levels:
            self._levels[level] = self.volume.level(level).grid_level()
        return self._levels[level]

    def render(self, geometry: Geometry, region: Region, *, step: float = 1.0) -> RenderResult:
        """Render ``region`` of ``geometry`` with one output pixel per ``step`` full-resolution pixels."""
        if step <= 0:
            raise ValueError(f"step must be positive, got {step}")
        surface, origin = as_surface(geometry)
        raster = surface_raster(surface, origin, region, step)
        level = self.level_for_step(step)
        result = grid.sample_grid(
            [self._grid_level(level)],
            surface=surface,
            raster=raster,
            interpolation=self.settings.interpolation,
            order=self.settings.order,
            offsets=self.settings.offsets,
        )
        values = np.asarray(result.values, dtype=np.float32)
        return RenderResult(values, region, float(step), self.settings.offsets, level)

    def render_points(self, xyz: np.ndarray, normals: np.ndarray, *, step: float = 1.0) -> np.ndarray:
        """CT at prepared per-pixel points: (layers, rows, cols) float32, NaN where ``xyz`` is not finite.

        ``xyz`` and ``normals`` are (rows, cols, 3), as :func:`flatten.pixel_points`
        gives them. The level (from ``step``), the CT interpolation and the offsets
        along the normal are those of :meth:`render`, so an image made from
        prepared points and one rendered from a surface are read identically.
        """
        xyz = np.asarray(xyz, dtype=np.float32)
        valid = np.isfinite(xyz).all(axis=-1)
        result = grid.sample_grid(
            [self._grid_level(self.level_for_step(step))],
            xyz=np.where(valid[..., None], xyz, np.float32(0.0)),
            normals=np.where(valid[..., None], np.asarray(normals, dtype=np.float32), np.float32(0.0)),
            order=self.settings.order,
            offsets=self.settings.offsets,
        )
        return np.where(valid[None], np.asarray(result.values, dtype=np.float32), np.float32(np.nan))

    def iter_tiles(
        self, geometry: Geometry, region: Region, *, step: float = 1.0, tile: int = 512
    ) -> Iterator[tuple[tuple[int, int], RenderResult]]:
        """Render ``region`` in tiles of at most ``tile`` output pixels a side.

        Yields ``((row, col), result)`` with the tile's offset in the full output,
        so a large region is never sampled (or held) at once.
        """
        rows, cols = output_shape(region, step)
        for r in range(0, rows, tile):
            for c in range(0, cols, tile):
                sub = Region(
                    region.row + r * step,
                    region.col + c * step,
                    min(tile, rows - r) * step,
                    min(tile, cols - c) * step,
                )
                yield (r, c), self.render(geometry, sub, step=step)


@dataclass(frozen=True)
class DisplayWindow:
    """A fixed intensity window mapping raw CT to uint8 for display.

    Compute it once (e.g. from the original surface) and reuse it for every
    image that is compared, so differences are not normalization artefacts.
    """

    low: float
    high: float

    @classmethod
    def from_values(cls, values: np.ndarray, percentiles: tuple[float, float] = (0.5, 99.5)) -> "DisplayWindow":
        finite = np.asarray(values)[np.isfinite(values)]
        if finite.size == 0:
            return cls(0.0, 255.0)
        low, high = np.percentile(finite, percentiles)
        if high <= low:
            high = low + 1.0
        return cls(float(low), float(high))

    def to_uint8(self, values: np.ndarray) -> np.ndarray:
        """Window ``values`` to uint8; pixels without a value become 0."""
        scaled = (np.asarray(values, dtype=np.float32) - self.low) * (255.0 / (self.high - self.low))
        scaled = np.where(np.isfinite(scaled), scaled, 0.0)
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
