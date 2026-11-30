"""Select and open a segment surface together with the CT volume it was traced in.

Everything is opened lazily through ``vc_reader``: the tifxyz vertex grid is read
whole (it is small), while the CT volume is a pyramid of chunked arrays whose
chunks are fetched only when a render needs them. Remote volumes are cached on
disk under ``cache_dir`` and in memory up to ``memory_cache_bytes``.

Two entry points:

* :func:`find_segment` + :func:`open_segment` select a published segment through
  the Open Data catalog (``vc_reader.load``), by scroll, segment and (optionally)
  volume id. ``data_root`` reads a local mirror of the Open Data bucket instead of
  streaming, wherever the mirrored path exists.
* :func:`open_local_segment` opens a tifxyz directory and a Zarr volume given as
  paths or URLs, for data that is not in the catalog.

Coordinates: tifxyz vertices are XYZ, in level-0 voxels of the volume once the
registration affine is applied. Volume arrays are ZYX.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from vc_reader import tifxyz
from vc_reader.reader import ZarrGroup, open_group

OPEN_DATA_HTTP_ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
OPEN_DATA_S3_ROOT = "s3://vesuvius-challenge-open-data/"
DEFAULT_MEMORY_CACHE_BYTES = 2 << 30

_IDENTITY_3X4 = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0))


@dataclass(frozen=True)
class SegmentRef:
    """Where a segment surface and its CT volume live; no data is opened."""

    surface_location: str
    volume_location: str
    scroll_id: str = ""
    segment_id: str = ""
    volume_id: str = ""
    # Row-major 3x4 affine from tifxyz XYZ to level-0 volume XYZ.
    xyz_to_volume: tuple[tuple[float, ...], ...] = _IDENTITY_3X4
    spacing_um: float | None = None

    @property
    def name(self) -> str:
        if self.scroll_id or self.segment_id:
            return f"{self.scroll_id}/{self.segment_id}@{self.volume_id}"
        return Path(self.surface_location.rstrip("/")).name


@dataclass(frozen=True)
class Region:
    """A rectangle of the flattened segment, in full-resolution surface pixels.

    Full-resolution pixels are the units of a ``vc_render_tifxyz`` render: one
    pixel spans ``scale`` stored grid cells, about one voxel on the surface.
    """

    row: float
    col: float
    height: float
    width: float

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0:
            raise ValueError(f"region size must be positive, got {self.height}x{self.width}")

    @classmethod
    def parse(cls, text: str) -> "Region":
        """``"row,col,height,width"`` in full-resolution pixels."""
        parts = [float(v) for v in text.split(",")]
        if len(parts) != 4:
            raise ValueError(f"region must be 'row,col,height,width', got {text!r}")
        return cls(*parts)

    @classmethod
    def centered(cls, center_row: float, center_col: float, height: float, width: float) -> "Region":
        return cls(center_row - height / 2.0, center_col - width / 2.0, height, width)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(row0, col0, row1, col1)`` in full-resolution pixels."""
        return self.row, self.col, self.row + self.height, self.col + self.width

    def stored_bounds(self, scale: tuple[float, float]) -> tuple[float, float, float, float]:
        """``(row0, col0, row1, col1)`` in stored grid cells."""
        sy, sx = scale
        return self.row * sy, self.col * sx, (self.row + self.height) * sy, (self.col + self.width) * sx


@dataclass
class SegmentData:
    """An opened segment: its surface (in volume coordinates) and its CT pyramid."""

    ref: SegmentRef
    surface: tifxyz.Surface
    volume: ZarrGroup
    _closed: bool = field(default=False, repr=False)

    @property
    def full_shape(self) -> tuple[int, int]:
        """Rows and columns of the full-resolution flattened image."""
        return tuple(int(v) for v in self.surface.full_shape)

    def full_region(self) -> Region:
        rows, cols = self.full_shape
        return Region(0, 0, rows, cols)

    def valid_bounding_region(self) -> Region:
        """The full-resolution rectangle around the surface's valid vertices."""
        valid = np.asarray(self.surface.valid)
        rows = np.flatnonzero(valid.any(axis=1))
        cols = np.flatnonzero(valid.any(axis=0))
        if rows.size == 0:
            raise ValueError(f"{self.ref.name} has no valid vertices")
        sy, sx = self.surface.scale
        return Region(rows[0] / sy, cols[0] / sx, (rows[-1] - rows[0] + 1) / sy, (cols[-1] - cols[0] + 1) / sx)

    def close(self) -> None:
        if not self._closed:
            self.volume.close()
            self._closed = True

    def __enter__(self) -> "SegmentData":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def localize(location: str, data_root: str | os.PathLike[str] | None) -> str:
    """The local mirror of an Open Data ``location`` under ``data_root``, if it exists there.

    ``data_root`` mirrors the bucket's key layout (``<root>/PHerc0172/volumes/...``).
    Locations outside the bucket, or absent from the mirror, are returned unchanged.
    """
    if data_root is None:
        return location
    for prefix in (OPEN_DATA_HTTP_ROOT, OPEN_DATA_S3_ROOT):
        if location.startswith(prefix):
            local = Path(data_root) / location[len(prefix):]
            if local.exists():
                return str(local)
    return location


def _catalog(catalog=None):
    if catalog is not None:
        return catalog
    from vc_reader import load

    return load()


def _registered_geometry(segment) -> list[Any]:
    """The segment's tifxyz geometry assets that are registered to a volume, in ID order."""
    out = []
    for asset in segment.geometry:
        registration = asset.source.registration
        if registration is None or getattr(registration, "volume_id", None) is None:
            continue
        if registration.surface.geometry.format != "tifxyz":
            continue
        out.append(asset)
    return out


def list_segments(scroll_id: str, *, catalog=None) -> list[dict[str, Any]]:
    """The scroll's segments with the volumes their tifxyz surfaces are registered to."""
    scroll = _catalog(catalog).scrolls[scroll_id]
    rows = []
    for segment in scroll.segments:
        volumes = sorted({a.source.registration.volume_id for a in _registered_geometry(segment)})
        rows.append({"segment_id": segment.id, "volume_ids": volumes})
    return rows


def find_segment(scroll_id: str, segment_id: str, volume_id: str | None = None, *, catalog=None) -> SegmentRef:
    """The catalog's tifxyz surface of a segment and the CT volume it is registered to.

    ``volume_id`` picks one of the registered volumes; without it the first in ID
    order is used.
    """
    scroll = _catalog(catalog).scrolls[scroll_id]
    segment = scroll.segments[segment_id]
    candidates = _registered_geometry(segment)
    if not candidates:
        raise LookupError(f"{scroll_id}/{segment_id} has no tifxyz surface registered to a volume")
    by_volume = {}
    for asset in candidates:
        by_volume.setdefault(asset.source.registration.volume_id, asset)
    if volume_id is None:
        volume_id = sorted(by_volume)[0]
    if volume_id not in by_volume:
        raise LookupError(
            f"{scroll_id}/{segment_id} has no surface registered to volume {volume_id!r}; "
            f"registered volumes: {sorted(by_volume)}"
        )
    asset = by_volume[volume_id]
    registered = asset.source.registration.surface
    volume = scroll.volumes[volume_id]
    affine = tuple(tuple(float(v) for v in row) for row in registered.xyz_to_volume.matrix)
    spacing = registered.spacing_um
    return SegmentRef(
        surface_location=registered.geometry.location,
        volume_location=volume.source.storage.location,
        scroll_id=scroll_id,
        segment_id=segment_id,
        volume_id=volume_id,
        xyz_to_volume=affine,
        spacing_um=None if spacing is None else float(spacing[0]),
    )


def _apply_affine(surface: tifxyz.Surface, affine) -> tifxyz.Surface:
    matrix = np.asarray(affine, dtype=np.float64)
    if np.array_equal(matrix, np.asarray(_IDENTITY_3X4)):
        return surface
    valid = np.asarray(surface.valid)
    xyz = np.asarray(surface.xyz, dtype=np.float64)
    moved = xyz @ matrix[:, :3].T + matrix[:, 3]
    out = np.where(valid[..., None], moved, -1.0).astype(np.float32)
    return tifxyz.Surface(out, mask=valid.astype(np.uint8), scale=surface.scale, uuid=surface.uuid)


def _volume_options(cache_dir, memory_cache_bytes, offline, cache_max_bytes=None, threads=None) -> dict[str, Any]:
    options: dict[str, Any] = {"memory_cache": memory_cache_bytes}
    if cache_dir is not None:
        options["cache_dir"] = os.fspath(cache_dir)
        if cache_max_bytes is not None:
            options["cache_max_bytes"] = int(cache_max_bytes)
    if offline:
        options["offline"] = True
    if threads is not None:
        options["threads"] = int(threads)
    return options


def open_volume(
    ref: SegmentRef,
    *,
    data_root: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    memory_cache_bytes: int = DEFAULT_MEMORY_CACHE_BYTES,
    offline: bool = False,
    cache_max_bytes: int | None = None,
    threads: int | None = None,
) -> ZarrGroup:
    """The volume pyramid of ``ref`` alone, without reading its surface. The options are those of :func:`open_segment`."""
    return open_group(localize(ref.volume_location, data_root), **_volume_options(cache_dir, memory_cache_bytes, offline, cache_max_bytes, threads))


def open_segment(
    ref: SegmentRef,
    *,
    data_root: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    memory_cache_bytes: int = DEFAULT_MEMORY_CACHE_BYTES,
    offline: bool = False,
    cache_max_bytes: int | None = None,
    threads: int | None = None,
    volume: ZarrGroup | None = None,
) -> SegmentData:
    """Read the surface and open the volume pyramid of ``ref``.

    Remote volumes stream chunk by chunk; ``cache_dir`` keeps fetched chunks, and
    the surface's files, on disk for later runs (at most ``cache_max_bytes`` of them, oldest dropped first), and
    ``offline=True`` then reads from that cache alone. ``memory_cache_bytes`` bounds
    the decoded chunks kept in memory, least recently used dropped first.
    ``threads`` is the reader's read/decode thread count (its default if ``None``).
    ``volume`` is an already opened pyramid to use instead of opening one: the
    segments of one scroll can share it, and its caches. Closing any of them
    closes it.
    """
    surface_location = localize(ref.surface_location, data_root)
    volume_location = localize(ref.volume_location, data_root)
    options = _volume_options(cache_dir, memory_cache_bytes, offline, cache_max_bytes, threads)
    surface = tifxyz.read(surface_location, **options)  # a surface is read whole: from the cache, far faster than from the network
    surface = _apply_affine(surface, ref.xyz_to_volume)
    if volume is None:
        volume = open_group(volume_location, **options)
    resolved = SegmentRef(
        surface_location=surface_location,
        volume_location=volume_location,
        scroll_id=ref.scroll_id,
        segment_id=ref.segment_id,
        volume_id=ref.volume_id,
        xyz_to_volume=ref.xyz_to_volume,
        spacing_um=ref.spacing_um,
    )
    return SegmentData(resolved, surface, volume)


def open_local_segment(
    surface_location: str | os.PathLike[str],
    volume_location: str | os.PathLike[str],
    *,
    xyz_to_volume=_IDENTITY_3X4,
    cache_dir: str | os.PathLike[str] | None = None,
    memory_cache_bytes: int = DEFAULT_MEMORY_CACHE_BYTES,
    offline: bool = False,
    cache_max_bytes: int | None = None,
    threads: int | None = None,
) -> SegmentData:
    """Open a tifxyz directory and an OME-Zarr volume group by path or URL."""
    ref = SegmentRef(
        surface_location=os.fspath(surface_location),
        volume_location=os.fspath(volume_location),
        xyz_to_volume=tuple(tuple(float(v) for v in row) for row in xyz_to_volume),
    )
    return open_segment(ref, cache_dir=cache_dir, memory_cache_bytes=memory_cache_bytes, offline=offline,
                        cache_max_bytes=cache_max_bytes, threads=threads)
