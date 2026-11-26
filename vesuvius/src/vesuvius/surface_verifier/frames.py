"""Progressive frames of a flattened segment, for interactive viewers.

A viewer never waits for CT. It asks for a :class:`View` (a rectangle of the
flattened segment, a sampling step, a pyramid level, some depth offsets) and gets
:class:`Frame` objects back: the first at once, drawn from whatever the reader's
caches already hold, then sharper ones while the missing chunks are read in the
background. This is ``vc_reader.grid``'s progressive model (``sample_grid_cached``
draws from the caches, coarser levels filling the holes; ``load`` reads what a
frame lacked), with the reads split into blocks ordered from the view's centre so
that a view the user has left is abandoned after the blocks in flight.

* :class:`FrameSource` plans, draws and loads; it holds no thread.
* :class:`FrameLoop` runs it: one thread draws the latest view, a few read
  blocks, and every frame goes to a callback. The latest view always wins.

A view's first frame waits only for its coarse preview (a few chunks, when no
level is cached there yet), so a new place never draws blank. Then a level two
steps coarser than the target is read under the whole view (a sixteenth of the
pixels: quick, and four times sharper than nothing), and the target level fills
in block by block.

What is loaded is exactly what the views need; what stays loaded is the reader's
chunk cache (``memory_cache`` of the opened volume, least recently used first),
so chunks of places the user has left are dropped as new ones come in.

The level is the caller's choice and is what a loaded frame shows. Two
exceptions keep the viewer responsive, both visible in the frame: while chunks
of the level are missing, coarser levels fill in (``Frame.source``), and a view
that would need more than ``max_level_pixels`` of the level (the whole segment at
level 0, say) is drawn from the level matching its step instead
(``Plan.overview``). A box (a view of several depths, for 3D) sampled coarser
than its level is always drawn from the level matching its step: a finer level
would be read eight times over per octave for the same picture.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
from vc_reader import grid
from vc_reader.reader import ZarrGroup

from .data import Region
from .render import Geometry, as_surface, surface_raster

LEVEL_NONE = grid.LEVEL_NONE  # Frame.source: the surface has no point there
LEVEL_MISSING = grid.LEVEL_MISSING  # Frame.source: no level's chunks were loaded yet

DEFAULT_MAX_LEVEL_PIXELS = 8 << 20  # of the chosen level under one view; beyond it: an overview
BLOCK_PIXELS = 512  # frame pixels per side of one background read
# A block's missing chunks are found by sampling it sparsely: every 8 voxels of the
# level read across the surface and at least every 16 of its voxels in depth, against
# chunks of 100+ voxels. The few chunks that misses are read by a last exact pass.
DISCOVERY_VOXELS = 8.0
DISCOVERY_DEPTH = 16.0
REFINE_LEVELS = 2  # the intermediate level read before the target: this many levels coarser


@dataclass(frozen=True)
class View:
    """What a viewer wants drawn.

    ``region`` is in full-resolution surface pixels, ``step`` is surface pixels per
    frame pixel, ``level`` the pyramid level to show and ``offsets`` the depths
    along the normal (level-0 voxels), one frame layer each.
    """

    region: Region
    step: float
    level: int
    offsets: tuple[float, ...] = (0.0,)


@dataclass(frozen=True)
class Plan:
    """How a view is drawn: the pixel grid and the pyramid levels sampled."""

    view: View
    region: Region  # the drawn rectangle: the view's, snapped outwards to the step grid
    shape: tuple[int, int]  # frame rows and columns
    levels: tuple[int, ...]  # pyramid levels sampled: the target, then the fallbacks
    overview: bool  # the view is too large for its level; the target is a coarser one

    @property
    def target(self) -> int:
        return self.levels[0]


@dataclass
class Frame:
    """One drawing of a plan, per geometry.

    ``values[name]`` is (layers, rows, cols) in the volume's dtype (0 without a
    value). ``source[name]`` is (rows, cols) int8: the index into ``plan.levels``
    that supplied the pixel, or ``LEVEL_NONE`` / ``LEVEL_MISSING``.
    """

    plan: Plan
    values: dict[str, np.ndarray]
    source: dict[str, np.ndarray]
    serial: int = 0
    loading: bool = False  # background reads for this view are queued or running
    error: str = ""

    @property
    def loaded(self) -> float:
        """Fraction of the pixels with a surface point that come from the target level."""
        on_surface = sum(int((s != LEVEL_NONE).sum()) for s in self.source.values())
        if on_surface == 0:
            return 1.0
        return sum(int((s == 0).sum()) for s in self.source.values()) / on_surface

    @property
    def complete(self) -> bool:
        return all(not _incomplete(s).any() for s in self.source.values())


def _incomplete(source: np.ndarray) -> np.ndarray:
    return (source > 0) | (source == LEVEL_MISSING)


def view_for_camera(
    center: tuple[float, float],
    zoom: float,
    canvas: tuple[float, float],
    *,
    level: int,
    offsets: tuple[float, ...],
    extent: tuple[float, float],
    margin: float = 0.0,
    snap: int = 0,
) -> View | None:
    """The view under a camera looking straight at the flattened segment.

    ``center`` is (row, col) in surface pixels, ``zoom`` screen pixels per surface
    pixel and ``canvas`` its (height, width) in screen pixels. The frame is sampled
    at about screen resolution (the step is the quarter-octave at or below one
    screen pixel), but no finer than the level's own pixels (``2**level`` surface
    pixels): zooming in magnifies them. ``margin`` widens the view by that fraction
    on each side, so a pan shows drawn pixels before its own frame lands.

    ``snap`` (frame pixels) makes views stable under small camera moves, so a
    viewer asks for a new frame only now and then: the rectangle's edges move
    outwards to multiples of it. The view is clipped to the segment's ``extent``
    (rows, cols); ``None`` when the camera looks past it.
    """
    if zoom <= 0 or canvas[0] <= 0 or canvas[1] <= 0:
        return None
    screen = 2.0 ** (math.floor(math.log2(1.0 / zoom) * 4.0 + 1e-9) / 4.0)
    step = max(screen, 2.0**level)
    unit = snap * step
    half = [canvas[0] / zoom * (0.5 + margin), canvas[1] / zoom * (0.5 + margin)]
    low = [center[0] - half[0], center[1] - half[1]]
    high = [center[0] + half[0], center[1] + half[1]]
    if unit > 0:
        low = [math.floor(v / unit) * unit for v in low]
        high = [math.ceil(v / unit) * unit for v in high]
    r0, r1 = max(0.0, low[0]), min(float(extent[0]), high[0])
    c0, c1 = max(0.0, low[1]), min(float(extent[1]), high[1])
    if r1 - r0 < step or c1 - c0 < step:
        return None
    return View(Region(r0, c0, r1 - r0, c1 - c0), step, level, tuple(float(o) for o in offsets))


def thin_offsets(offsets: tuple[float, ...], step: float) -> tuple[float, ...]:
    """``offsets`` at a spacing of about ``step`` voxels, for a box sampled every ``step`` pixels.

    Evenly spaced offsets finer than ``step`` are thinned to every n-th, keeping the
    one nearest the surface, so the box's voxels are about as deep as they are
    wide. Other offsets come back unchanged.
    """
    offsets = tuple(float(o) for o in offsets)
    if len(offsets) < 3:
        return offsets
    gaps = np.diff(offsets)
    if not (gaps[0] > 0 and np.allclose(gaps, gaps[0])):
        return offsets
    stride = int(step / gaps[0] + 1e-9)
    if stride < 2:
        return offsets
    surface = int(np.argmin(np.abs(offsets)))
    return offsets[surface % stride :: stride]


def box_for_camera(
    center: tuple[float, float],
    zoom: float,
    canvas: tuple[float, float],
    *,
    level: int,
    offsets: tuple[float, ...],
    extent: tuple[float, float],
    max_voxels: int,
    max_side: int,
    snap: int = 0,
    step: float | None = None,
) -> View | None:
    """The box of a 3D view: every depth of a rectangle around the camera centre.

    A camera in 3D turns and tilts, so what it sees is not the rectangle under the
    canvas. The box is therefore as large as ``max_voxels`` allow (and at most
    ``max_side`` frame pixels a side), whatever the zoom: zooming in magnifies it
    and never crops it.

    The step is the level's own (``2**level``) or, when zoomed out, the power of
    two nearest one screen pixel, with the depths thinned to match
    (:func:`thin_offsets`), so a box covers more of the segment the further out
    the camera is. From the step at which the whole segment fits, the box is the
    whole segment and no longer depends on the camera at all. Pass the previous
    box's ``step`` to keep it until the zoom has clearly left it (no flicker
    between two steps at a boundary).

    Otherwise the box has the canvas's proportions and its centre follows the
    camera in steps of ``snap`` frame pixels. It is clipped to the segment's
    ``extent`` (rows, cols); ``None`` when the camera looks past it.
    """
    if zoom <= 0 or canvas[0] <= 0 or canvas[1] <= 0:
        return None
    offsets = tuple(float(o) for o in offsets)
    native = 2.0**level

    def shape(at: float) -> tuple[int, int, int]:
        return math.ceil(extent[0] / at), math.ceil(extent[1] / at), len(thin_offsets(offsets, at))

    def fits(at: float) -> bool:
        rows, cols, layers = shape(at)
        return rows <= max_side and cols <= max_side and rows * cols * layers <= max_voxels

    whole = native  # the finest step at which the whole segment is one box
    while not fits(whole) and max(extent) / whole > 1.0:
        whole *= 2.0
    octaves = math.log2(step / native) if step else -1.0
    kept = octaves >= 0 and octaves == round(octaves) and 0.6 <= zoom * step <= 1.7
    if not kept:
        step = max(native, 2.0 ** round(math.log2(1.0 / zoom)))
    if step >= whole:
        return View(Region(0.0, 0.0, float(extent[0]), float(extent[1])), whole, level, thin_offsets(offsets, whole))

    layers = thin_offsets(offsets, step)
    pixels = max_voxels / len(layers)
    half = [
        min(max_side, math.sqrt(pixels * canvas[0] / canvas[1])) * step / 2.0,
        min(max_side, math.sqrt(pixels * canvas[1] / canvas[0])) * step / 2.0,
    ]
    unit = snap * step
    middle = [round(c / unit) * unit for c in center] if unit > 0 else list(center)
    r0, r1 = max(0.0, middle[0] - half[0]), min(float(extent[0]), middle[0] + half[0])
    c0, c1 = max(0.0, middle[1] - half[1]), min(float(extent[1]), middle[1] + half[1])
    if r1 - r0 < step or c1 - c0 < step:
        return None
    return View(Region(r0, c0, r1 - r0, c1 - c0), step, level, layers)


class FrameSource:
    """Plans, draws and loads frames of one or more geometries on a CT volume."""

    def __init__(
        self,
        volume: ZarrGroup,
        geometries: Mapping[str, Geometry],
        *,
        interpolation: str = "bicubic",
        order: int = 1,
        max_level_pixels: int = DEFAULT_MAX_LEVEL_PIXELS,
    ) -> None:
        if not geometries:
            raise ValueError("at least one geometry is required")
        self.levels = [volume.level(i).grid_level() for i in range(len(volume.levels))]
        self.dtype = np.dtype(volume.level(0).dtype)
        self.surfaces = {name: as_surface(geometry) for name, geometry in geometries.items()}
        self.interpolation = interpolation
        self.order = order
        self.max_level_pixels = int(max_level_pixels)

    @property
    def num_levels(self) -> int:
        return len(self.levels)

    def plan(self, view: View) -> Plan:
        if not 0 <= view.level < self.num_levels:
            raise ValueError(f"level {view.level} outside 0..{self.num_levels - 1}")
        if view.step <= 0:
            raise ValueError(f"step must be positive, got {view.step}")
        step = float(view.step)
        r0, c0, r1, c1 = view.region.bounds
        # Frame pixels sit on multiples of the step, so panning does not shift the samples.
        row = math.floor(r0 / step + 1e-9)
        col = math.floor(c0 / step + 1e-9)
        rows = max(1, math.ceil(r1 / step - 1e-9) - row)
        cols = max(1, math.ceil(c1 / step - 1e-9) - col)
        region = Region(row * step, col * step, rows * step, cols * step)
        target = view.level
        overview = region.height * region.width / 4.0**view.level > self.max_level_pixels
        if overview or len(view.offsets) > 1:
            # The level whose voxels are nearest one frame pixel. An overview is not the
            # chosen level anyway, so it should be quick before it is crisp; a box at a
            # coarser step would read the finer level's depth for nothing.
            target = min(self.num_levels - 1, max(view.level, int(math.floor(math.log2(step) + 0.5))))
            overview = target != view.level
        fallbacks = grid.fallback_levels(self.levels, target, cols, rows, 1.0 / step)
        return Plan(view, region, (rows, cols), tuple(range(target, target + 1 + fallbacks)), overview)

    def _sample(self, name: str, levels: tuple[int, ...], region: Region, step: float, offsets, pending=None):
        surface, origin = self.surfaces[name]
        return grid.sample_grid_cached(
            [self.levels[i] for i in levels],
            surface=surface,
            raster=surface_raster(surface, origin, region, step),
            interpolation=self.interpolation,
            order=self.order,
            offsets=offsets,
            pending=pending,
        )

    def _as_dtype(self, values: np.ndarray) -> np.ndarray:
        values = np.array(values, dtype=np.float32, copy=not values.flags.writeable)
        np.nan_to_num(values, copy=False, nan=0.0)
        if self.dtype.kind in "ui":
            values += 0.5  # CT is non-negative: truncation after +0.5 rounds
            return values.astype(self.dtype)
        return values.astype(self.dtype, copy=False)

    def render(self, plan: Plan) -> Frame:
        """Draw ``plan`` from the caches alone; returns at once."""
        values, source = {}, {}
        for name in self.surfaces:
            result = self._sample(name, plan.levels, plan.region, plan.view.step, plan.view.offsets)
            values[name] = self._as_dtype(result.values)
            source[name] = np.asarray(result.level)
        return Frame(plan, values, source)

    def blocks(self, plan: Plan, frame: Frame | None = None, size: int = BLOCK_PIXELS) -> list[Region]:
        """The plan's rectangle cut into read blocks, nearest the centre first.

        With ``frame``, blocks it already draws wholly from the target level are left out.
        """
        rows, cols = plan.shape
        step = plan.view.step
        out = []
        for i in range(0, rows, size):
            for j in range(0, cols, size):
                i1, j1 = min(rows, i + size), min(cols, j + size)
                if frame is not None and not any(_incomplete(s[i:i1, j:j1]).any() for s in frame.source.values()):
                    continue
                distance = math.hypot((i + i1) / 2 - rows / 2, (j + j1) / 2 - cols / 2)
                out.append((distance, Region(plan.region.row + i * step, plan.region.col + j * step,
                                             (i1 - i) * step, (j1 - j) * step)))
        return [region for _, region in sorted(out, key=lambda item: item[0])]

    def _load(self, level: int, region: Region, view: View, *, exact: bool) -> None:
        """Read the chunks of ``level`` that drawing ``region`` of ``view`` lacks."""
        step, offsets = view.step, view.offsets
        if not exact:
            step = max(step, DISCOVERY_VOXELS * 2.0**level)
            if len(offsets) > 1:
                kept = [offsets[0]]
                for offset in offsets[1:-1]:
                    if abs(offset - kept[-1]) >= DISCOVERY_DEPTH * 2.0**level:
                        kept.append(offset)
                offsets = tuple(kept) + offsets[-1:]
        for name in self.surfaces:
            pending = grid.Pending()
            self._sample(name, (level,), region, step, offsets, pending)
            if not pending.empty:
                grid.load(pending)

    def load_preview(self, plan: Plan) -> None:
        """Read the plan's coarsest level under the whole view: a few chunks, a quick preview."""
        if len(plan.levels) > 1:
            self._load(plan.levels[-1], plan.region, plan.view, exact=False)

    def load_refinement(self, plan: Plan) -> None:
        """Read the level ``REFINE_LEVELS`` above the target under the whole view."""
        level = plan.target + REFINE_LEVELS
        if level in plan.levels[1:]:
            self._load(level, plan.region, plan.view, exact=False)

    def load_block(self, plan: Plan, region: Region, *, exact: bool = False) -> None:
        """Read the target level's chunks under ``region`` (one of :meth:`blocks`).

        Sparse discovery by default; ``exact`` samples every frame pixel and layer.
        """
        self._load(plan.target, region, plan.view, exact=exact)

    def load(self, plan: Plan) -> Frame:
        """Read everything the plan needs and draw it (blocking; for scripts and tests)."""
        self.load_block(plan, plan.region, exact=True)
        return self.render(plan)


@dataclass
class _State:
    view: View | None = None
    serial: int = 0
    jobs: deque = field(default_factory=deque)
    finish: Callable[[], None] | None = None  # the exact pass: runs when the jobs are done
    jobs_serial: int = 0
    active: Counter = field(default_factory=Counter)
    dirty: bool = False
    closed: bool = False
    error: str = ""


class FrameLoop:
    """Draws the latest view in the background and keeps refining it.

    ``on_frame(frame)`` is called from the drawing thread: first with what the
    caches hold, then about every ``refresh`` seconds while reads land, and once
    more when they are done (``frame.loading`` False). Frames carry the ``serial``
    of their :meth:`show` call, so a receiver can drop late ones.
    """

    def _busy(self, serial: int) -> bool:
        """Reads for the view ``serial`` are queued or running (call with the lock held)."""
        state = self._state
        return state.jobs_serial == serial and (
            bool(state.jobs) or state.finish is not None or state.active[serial] > 0
        )

    def __init__(
        self,
        source: FrameSource,
        on_frame: Callable[[Frame], None],
        *,
        loaders: int = 6,
        refresh: float = 0.25,
    ) -> None:
        self.source = source
        self.on_frame = on_frame
        self.refresh = float(refresh)
        self._state = _State()
        self._cond = threading.Condition()
        self._threads = [threading.Thread(target=self._draw, name="frames-draw", daemon=True)]
        self._threads += [
            threading.Thread(target=self._read, name=f"frames-read-{i}", daemon=True) for i in range(max(1, loaders))
        ]
        for thread in self._threads:
            thread.start()

    def show(self, view: View) -> int:
        """Make ``view`` the one being drawn; returns its serial."""
        state = self._state
        with self._cond:
            if view != state.view:
                state.view = view
                state.serial += 1
                state.jobs.clear()  # reads of the view just left: only the ones in flight finish
                state.finish = None
                self._cond.notify_all()
            return state.serial

    def close(self) -> None:
        with self._cond:
            self._state.closed = True
            self._cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=5.0)

    def _draw(self) -> None:
        state = self._state
        drawn = 0
        last = 0.0
        plan = None
        while True:
            with self._cond:
                while True:
                    if state.closed:
                        return
                    if state.serial != drawn:
                        break
                    # While reads run, chunks land all the time: draw at a steady pace,
                    # and once more after the last read.
                    if state.dirty or self._busy(drawn):
                        remaining = last + self.refresh - time.monotonic()
                        if remaining <= 0:
                            break
                        self._cond.wait(remaining)
                    else:
                        self._cond.wait()
                view, serial = state.view, state.serial
                new = serial != drawn
                state.dirty = False
                # Taken before drawing: a frame drawn while reads were still running is
                # not the final one, even if they end while it is drawn.
                loading = not new and self._busy(serial)
            try:
                if new:
                    plan = self.source.plan(view)
                frame = self.source.render(plan)
                preview_error = ""
                if new and any((s == LEVEL_MISSING).any() for s in frame.source.values()):
                    # Nothing cached there at any level: a few coarse chunks first, so the
                    # view's first frame is a preview and not a blank.
                    try:
                        self.source.load_preview(plan)
                    except Exception as exc:
                        preview_error = f"{type(exc).__name__}: {exc}"
                    frame = self.source.render(plan)
                jobs, finish = [], None
                if new and not frame.complete:
                    jobs = [lambda plan=plan: self.source.load_refinement(plan)]
                    jobs += [
                        lambda plan=plan, region=region: self.source.load_block(plan, region)
                        for region in self.source.blocks(plan, frame)
                    ]

                    def finish(plan=plan):  # what sparse discovery missed
                        self.source.load_block(plan, plan.region, exact=True)
            except Exception as exc:  # a view that cannot be drawn must not kill the loop
                with self._cond:
                    state.error = f"{type(exc).__name__}: {exc}"
                drawn = serial
                continue
            with self._cond:
                if new and state.serial == serial:
                    state.jobs = deque(jobs)
                    state.finish = finish
                    state.jobs_serial = serial
                    state.error = preview_error
                    loading = bool(jobs)
                    self._cond.notify_all()
                frame.loading = loading and state.serial == serial
                frame.error = state.error
            frame.serial = serial
            drawn = serial
            last = time.monotonic()
            self.on_frame(frame)

    def _read(self) -> None:
        state = self._state
        while True:
            with self._cond:
                while True:
                    if state.closed:
                        return
                    if state.jobs:
                        job = state.jobs.popleft()
                        break
                    if state.finish is not None and state.active[state.jobs_serial] == 0:
                        job, state.finish = state.finish, None
                        break
                    self._cond.wait()
                serial = state.jobs_serial
                state.active[serial] += 1
            error = ""
            try:
                job()
            except Exception as exc:  # e.g. the network; shown with the next frame
                error = f"{type(exc).__name__}: {exc}"
            with self._cond:
                state.active[serial] -= 1
                if state.active[serial] <= 0:
                    del state.active[serial]
                if error:
                    state.error = error
                state.dirty = True
                self._cond.notify_all()
