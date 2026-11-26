"""napari viewer for a flattened segment: 2D depth slices and a rotatable 3D slab.

The window never waits for CT. Each camera move asks :class:`~.frames.FrameLoop`
for the view on screen; a frame drawn from what is already loaded comes back in
tens of milliseconds (coarser levels standing in for missing chunks) and sharper
ones follow while the chunks under the view are read in the background, nearest
the centre first. napari keeps moving the last frame meanwhile, so pan and zoom
stay smooth. Only chunks under views are read; the reader's chunk cache drops the
least recently used ones.

* 2D: one depth layer of the area on screen, at screen resolution. napari's
  slider (or Ctrl+wheel, or the arrow keys) moves along the surface normal.
* 3D (napari's 2D/3D button, or the dock's): a box around the camera centre, as
  a volume: drag rotates, the wheel zooms. The box is as large as the voxel
  budget allows, not what the canvas covers, so zooming in never crops it; zoomed
  out it is sampled coarser and reaches further, up to the whole segment
  (:func:`~.frames.box_for_camera`). Under it lies a coarse sheet of the whole
  segment, so the shape and the surroundings of the box are always there.

W, A, S and D (held) or a middle-button drag move the view over the surface, in
2D and in 3D, whatever the 3D angle.

The level shown is the one chosen in the dock (default 0); zooming never changes
it. A view too large to read at that level (the whole segment at level 0) is
drawn as an overview from the level that matches the zoom, and the status line
says so. Several geometries are shown side by side (napari grid mode) with one
camera and the same level, settings and contrast.

A map of the whole segment (:class:`~.minimap.MiniMap`, its own dock) marks the
area on screen, or the 3D box and the camera's centre; clicking or dragging on it
moves the view there.
"""

from __future__ import annotations

import glob
import os
import sys
import threading
import time
from typing import Mapping

import napari
import numpy as np
from qtpy.QtCore import QObject, QTimer, Signal
from qtpy.QtWidgets import QApplication

from .data import Region, SegmentData
from .frames import Frame, FrameLoop, FrameSource, View, box_for_camera, view_for_camera
from .minimap import MiniMap
from .render import DisplayWindow, Geometry, RenderSettings

VIEW_MARGIN = 0.1  # 2D frames reach this fraction of the canvas past each edge
VIEW_SNAP = 128  # frame pixels: a frame's edges (2D) or a box's centre (3D) move in these steps
MAX_VOLUME_VOXELS = 48 << 20  # a 3D box, all layers: about 0.3 s to draw
MAX_VOLUME_SIDE = 2048  # frame pixels per side of a 3D box, if the graphics card takes such a texture
CANVAS_POLL_MS = 200  # napari has no canvas-resize event: the size is polled
MAP_PIXELS = 320  # the map's picture of the whole segment: frame pixels on its longer side
BACKDROP_PIXELS = 1024  # the 3D backdrop of the whole segment: frame pixels on its longer side
PAN_SPEED = 0.5  # of the canvas's shorter side per second, while a pan key is held
PAN_KEYS = {"W": (0.0, 1.0), "S": (0.0, -1.0), "A": (-1.0, 0.0), "D": (1.0, 0.0)}  # (right, up) on screen
PAN_TICK_MS = 16
WINDOW_SIZE = (1500, 950)  # of a window the viewer opens itself: room for the canvas beside the docks

HELP = (
    "move: W A S D, middle-drag, or the map\n"
    "wheel: zoom\n"
    "drag: pan in 2D, rotate in 3D\n"
    "depth: slider, Ctrl+wheel or arrow keys"
)


def use_gpu_on_wsl() -> bool:
    """Under WSL, make Mesa render on the GPU (its D3D12 driver) instead of the CPU.

    WSLg's default OpenGL falls back to llvmpipe, a software renderer, which makes
    every redraw (and 3D most of all) slow. Call before the first window is
    created. Does nothing elsewhere, or when the driver choice is already made.
    """
    if not sys.platform.startswith("linux") or not os.path.exists("/dev/dxg"):
        return False
    if any(name in os.environ for name in ("GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE", "MESA_LOADER_DRIVER_OVERRIDE")):
        return False
    driver_dirs = [os.environ.get("LIBGL_DRIVERS_PATH", ""), "/usr/lib/*/dri", "/usr/lib64/dri", "/usr/lib/dri"]
    if not any(glob.glob(os.path.join(d, "d3d12_dri.so")) for d in driver_dirs if d):
        return False
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    return True


def max_volume_side() -> int:
    """Frame pixels a 3D box may have per side: ``MAX_VOLUME_SIDE``, or the card's 3D texture limit."""
    try:
        from napari._vispy.utils.gl import get_max_texture_sizes

        limit = get_max_texture_sizes()[1]
    except Exception:  # no such helper in this napari, or no OpenGL: napari would downsample
        limit = None
    return MAX_VOLUME_SIDE if not limit else int(min(MAX_VOLUME_SIDE, limit))


def offset_axis(offsets: tuple[float, ...]) -> tuple[float, float, str]:
    """napari ``(scale, translate, label)`` of the depth axis.

    Evenly spaced offsets put the slider in voxels along the normal; others
    leave it as the layer index.
    """
    if len(offsets) > 1:
        steps = np.diff(offsets)
        if np.all(steps > 0) and np.allclose(steps, steps[0]):
            return float(steps[0]), float(offsets[0]), "offset (vx)"
        return 1.0, 0.0, "layer"
    return 1.0, float(offsets[0]), "offset (vx)"


class FrameArray:
    """What napari reads from: the latest frame of one panel, shaped (layers, rows, cols).

    A box holds every one of its layers. A 2D frame holds only the layer it was drawn
    for, and returns it for whichever layer is asked: the picture changes when a
    new frame arrives, not when the slider moves, so there is never a stale or
    blank plane on screen. Asked for the whole stack, it gives that plane at its
    index and zeros elsewhere.
    """

    def __init__(self, values: np.ndarray, layers: int, index: int | None = None) -> None:
        if values.ndim != 3 or values.shape[0] not in (1, layers):
            raise ValueError(f"frame values {values.shape} do not hold 1 or {layers} layers")
        self.values = values
        self.index = index if values.shape[0] != layers or layers == 1 else None
        if self.index is None and values.shape[0] != layers:
            raise ValueError("a single-layer frame needs its layer index")
        self.shape = (layers, values.shape[1], values.shape[2])
        self.dtype = values.dtype
        self.ndim = 3

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def __len__(self) -> int:
        return self.shape[0]

    def _stack(self) -> np.ndarray:
        if self.index is None or self.shape[0] == 1:
            return self.values
        out = np.zeros(self.shape, self.dtype)
        out[self.index] = self.values[0]
        return out

    def __getitem__(self, key) -> np.ndarray:
        key = key if isinstance(key, tuple) else (key,)
        if self.index is not None and key and isinstance(key[0], (int, np.integer)):
            if not -self.shape[0] <= key[0] < self.shape[0]:
                raise IndexError(f"layer {key[0]} out of range for {self.shape[0]} layers")
            return self.values[0][key[1:]]
        return self._stack()[key]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        out = self._stack()
        return out if dtype is None else out.astype(dtype)

    def replace(self, other: "FrameArray") -> bool:
        """Take ``other``'s pixels in place if it has this array's form; False otherwise."""
        if other.shape != self.shape or other.dtype != self.dtype or (other.index is None) != (self.index is None):
            return False
        self.values, self.index = other.values, other.index
        return True


class _Bridge(QObject):
    ready = Signal()
    map_ready = Signal()
    backdrop_ready = Signal()


class SegmentViewer:
    """A napari window on one or more geometries of a segment."""

    def __init__(
        self,
        segment: SegmentData,
        settings: RenderSettings,
        *,
        panels: Mapping[str, Geometry] | None = None,
        level: int = 0,
        region: Region | None = None,
        show: bool = True,
        viewer=None,
    ) -> None:
        self.segment = segment
        self.offsets = tuple(float(o) for o in settings.offsets)
        geometries = dict(panels or {"original": segment.surface})
        self.source = FrameSource(
            segment.volume, geometries, interpolation=settings.interpolation, order=settings.order
        )
        if not 0 <= level < self.source.num_levels:
            raise ValueError(f"level {level} outside 0..{self.source.num_levels - 1}")
        self.level = level
        self.auto_contrast = True
        self.depth_scale = 1.0  # 3D only: stretches the slab along the normal
        self.frame: Frame | None = None
        self._windows: dict[tuple[int, bool], DisplayWindow] = {}
        self._depth_index = int(np.argmin(np.abs(np.asarray(self.offsets))))
        self._cameras: dict[int, tuple] = {}
        self._cursor_text = ""
        self._serial = 0
        self._applied = 0
        self._latest: Frame | None = None
        self._latest_lock = threading.Lock()
        self._canvas = (0, 0)
        self._syncing = False  # set while the viewer itself moves napari's depth axis
        self._fitting = False  # set while the viewer itself places the camera
        self._moved = False  # the user has moved the camera
        self._closed = False
        self._home = region or segment.full_region()
        self._box_step: float | None = None  # of the last 3D box: kept until the zoom clearly leaves it
        self._volume_side: int | None = None
        self._held: set[str] = set()  # pan keys held down
        self._pan_time = 0.0
        if viewer is None:
            use_gpu_on_wsl()
            viewer = napari.Viewer(title=f"surface verifier - {segment.ref.name}", show=show)
            viewer.window.resize(*WINDOW_SIZE)
        self.viewer = viewer

        self._depth_step, self._depth_start, label = offset_axis(self.offsets)
        rows, cols = segment.full_shape
        dtype = self.source.dtype
        limits = (0.0, float(np.iinfo(dtype).max)) if dtype.kind in "ui" else (0.0, 1.0)
        self.layers = {}
        self.backdrops = {}
        self._backdrop_offset = self.offsets[self._depth_index]  # the layer nearest the surface
        for name in geometries:
            # 3D only: the whole segment, coarse, as a sheet under the box (drawn first).
            self.backdrops[name] = self.viewer.add_image(
                np.zeros((1, 2, 2), dtype),
                name=f"{name}: whole segment",
                colormap="gray",
                contrast_limits=limits,
                scale=(1.0, rows / 2.0, cols / 2.0),
                translate=(self._backdrop_offset, rows / 4.0, cols / 4.0),
                visible=False,
            )
            # Until the first frame: an empty image over the whole segment, so the
            # camera can be fitted to it.
            empty = FrameArray(np.zeros((1, 2, 2), dtype), len(self.offsets), self._depth_index)
            self.layers[name] = self.viewer.add_image(
                empty,
                name=name,
                colormap="gray",
                contrast_limits=limits,
                scale=(self._depth_step, rows / 2.0, cols / 2.0),
                translate=(self._depth_start, rows / 4.0, cols / 4.0),
                rendering="attenuated_mip",
                blending="translucent_no_depth",  # always over its backdrop, which cuts through it
            )
        self.viewer.dims.axis_labels = (label, "row", "col")
        self.viewer.grid.stride = 2  # a panel's backdrop and frames share a cell
        self.viewer.grid.enabled = len(self.layers) > 1
        self._set_depth_point()
        overlay = self.viewer.text_overlay
        overlay.visible = True
        overlay.font_size = 10
        overlay.position = "top_left"
        self.minimap = MiniMap(segment.full_region())
        self.minimap.picked.connect(self.center_on)
        self._build_controls()

        self._bridge = _Bridge()
        self._bridge.ready.connect(self._apply_latest)
        self._bridge.map_ready.connect(self._show_map)
        self._bridge.backdrop_ready.connect(self._show_backdrop)
        self._map: tuple[Frame | None, str] = (None, "")
        self._backdrop: Frame | None = None
        threading.Thread(target=self._load_map, name="minimap", daemon=True).start()
        self.loop = FrameLoop(self.source, self._deliver)
        self.fit()
        camera = self.viewer.camera
        camera.events.center.connect(self._on_camera)
        camera.events.zoom.connect(self._on_camera)
        self.viewer.dims.events.current_step.connect(self._on_depth)
        # Before napari redraws in the new display: give it the frame in that display's form.
        self.viewer.dims.events.ndisplay.connect(self._before_ndisplay, position="first")
        self.viewer.dims.events.ndisplay.connect(self._after_ndisplay, position="last")
        self.viewer.mouse_move_callbacks.append(self._on_mouse_move)
        self.viewer.mouse_drag_callbacks.append(self._on_drag)
        for key in PAN_KEYS:
            self.viewer.bind_key(key, self._pan_key(key), overwrite=True)
        self._pan_timer = QTimer()
        self._pan_timer.setInterval(PAN_TICK_MS)
        self._pan_timer.timeout.connect(self._pan_tick)
        app = QApplication.instance()
        if app is not None:  # a key released while another window has the focus is never reported
            app.focusChanged.connect(self._release_pan_keys)
        self._timer = QTimer()
        self._timer.setInterval(CANVAS_POLL_MS)
        self._timer.timeout.connect(self._poll_canvas)
        self._timer.start()
        self.request()

    # -- state ------------------------------------------------------------------------

    @property
    def three_d(self) -> bool:
        return self.viewer.dims.ndisplay == 3

    @property
    def depth_index(self) -> int:
        return self._depth_index

    def set_depth_index(self, index: int) -> None:
        """Show depth layer ``index`` (of the render offsets) in 2D."""
        self._depth_index = int(np.clip(index, 0, len(self.offsets) - 1))
        self._set_depth_point()
        self.request()

    def set_level(self, level: int) -> None:
        """Show pyramid level ``level``, at every zoom."""
        if not 0 <= level < self.source.num_levels:
            raise ValueError(f"level {level} outside 0..{self.source.num_levels - 1}")
        self.level = level
        if self._level_choice.value != level:
            self._level_choice.value = level
        self._update_map()  # a 3D box depends on the level
        self.request()

    def set_three_d(self, on: bool) -> None:
        self.viewer.dims.ndisplay = 3 if on else 2

    def set_depth_scale(self, factor: float) -> None:
        """Stretch the 3D slab along the normal by ``factor`` (1 is true to scale)."""
        self.depth_scale = float(factor)
        if self._stretch.value != self.depth_scale:
            self._stretch.value = self.depth_scale
        if self.three_d:
            self._place_backdrops()
            if self.frame is not None:
                self._show(self.frame)

    def go_to(self, region: Region, *, margin: float = 0.0) -> None:
        """Centre ``region`` (full-resolution pixels) and zoom to fit it."""
        r0, c0, r1, c1 = region.bounds
        height, width = self._cell_size()
        self._fitting = True
        try:
            self.viewer.camera.center = ((r0 + r1) / 2.0, (c0 + c1) / 2.0)
            self.viewer.camera.zoom = (1.0 - margin) * min(height / region.height, width / region.width)
        finally:
            self._fitting = False
        self._update_map()
        self.request()

    def center_on(self, row: float, col: float) -> None:
        """Move the view's centre to a surface pixel, keeping the zoom (and, in 3D, the angle)."""
        camera = self.viewer.camera
        depth = camera.center[0] if self.three_d else 0.0
        camera.center = (depth, float(row), float(col))

    def _screen_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """What one surface pixel along (row, col) moves on screen: its (right, up) parts.

        Returns the surface-plane parts of the screen's right and up directions, each
        as (row, col). In 2D these are the columns and the rows; in 3D they shrink as
        the camera tilts towards the surface.
        """
        if not self.three_d:
            return np.array([0.0, 1.0]), np.array([-1.0, 0.0])
        camera = self.viewer.camera
        view, up = np.asarray(camera.view_direction, float), np.asarray(camera.up_direction, float)
        return np.cross(view, up)[1:], up[1:]

    def pan(self, right: float, up: float) -> None:
        """Move the view over the surface by ``right`` and ``up`` screen pixels.

        The camera's centre stays on the surface plane and inside the segment, and
        the zoom and the 3D angle are kept: the same motion in 2D and in 3D.
        """
        camera = self.viewer.camera
        if camera.zoom <= 0 or (right == 0 and up == 0):
            return
        to_right, to_up = self._screen_axes()
        basis = np.array([to_right, to_up])
        if abs(np.linalg.det(basis)) >= 0.2:
            # The surface displacement that is (right, up) on screen.
            move = np.linalg.solve(basis, np.array([right, up], float))
        else:
            # Nearly edge-on: "up" is into the screen, along the view direction.
            ahead = np.asarray(camera.view_direction, float)[1:]
            ahead = ahead / max(float(np.linalg.norm(ahead)), 1e-9)
            side = to_right / max(float(np.linalg.norm(to_right)), 1e-9)
            if float(np.linalg.norm(to_right)) < 1e-3:
                side = np.array([-ahead[1], ahead[0]])
            move = right * side + up * ahead
        rows, cols = self.segment.full_shape
        row = float(np.clip(camera.center[-2] + move[0] / camera.zoom, 0.0, rows))
        col = float(np.clip(camera.center[-1] + move[1] / camera.zoom, 0.0, cols))
        camera.center = (camera.center[0] if self.three_d else 0.0, row, col)

    def _pan_key(self, key: str):
        def hold(_viewer):
            if not self._held:
                self._pan_time = time.monotonic()
                self._pan_timer.start()
            self._held.add(key)
            yield  # until the key is released
            self._held.discard(key)

        return hold

    def _release_pan_keys(self, *_) -> None:
        self._held.clear()

    def _pan_tick(self) -> None:
        if not self._held or self._closed:
            self._pan_timer.stop()
            return
        now = time.monotonic()
        elapsed, self._pan_time = min(now - self._pan_time, 0.1), now
        right = sum(PAN_KEYS[key][0] for key in self._held)
        up = sum(PAN_KEYS[key][1] for key in self._held)
        length = float(np.hypot(right, up))
        if length > 0:
            distance = PAN_SPEED * min(self._cell_size()) * elapsed / length
            self.pan(right * distance, up * distance)

    def _on_drag(self, _viewer, event):
        """Middle-button drag: the surface follows the cursor."""
        if event.button != 3:
            return
        last = np.asarray(event.pos, float)
        yield
        while event.type == "mouse_move":
            position = np.asarray(event.pos, float)
            self.pan(last[0] - position[0], position[1] - last[1])  # canvas y runs downwards
            last = position
            yield

    def fit(self) -> None:
        """Back to the start: the region the viewer opened on (the whole segment by default)."""
        self.go_to(self._home, margin=0.05)

    def fit_segment(self) -> None:
        self.go_to(self.segment.full_region(), margin=0.05)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._timer.stop()
            self._pan_timer.stop()
            self.loop.close()

    # -- requests ---------------------------------------------------------------------

    def _cell_size(self) -> tuple[float, float]:
        """Screen pixels (height, width) of one panel."""
        height, width = (float(v) for v in self.viewer._canvas_size)
        if self.viewer.grid.enabled:
            grid_rows, grid_cols = self.viewer.grid.actual_shape(2 * len(self.layers))
            height, width = height / grid_rows, width / grid_cols
        return height, width

    def visible_region(self) -> Region | None:
        """The part of the segment on screen (2D), or ``None`` when the camera looks past it."""
        camera = self.viewer.camera
        row, col = (float(v) for v in camera.center[-2:])
        height, width = self._cell_size()
        rows, cols = self.segment.full_shape
        half_h, half_w = height / (2.0 * camera.zoom), width / (2.0 * camera.zoom)
        r0, r1 = max(0.0, row - half_h), min(float(rows), row + half_h)
        c0, c1 = max(0.0, col - half_w), min(float(cols), col + half_w)
        return Region(r0, c0, r1 - r0, c1 - c0) if r1 > r0 and c1 > c0 else None

    def _update_map(self) -> None:
        """Mark the area on screen (2D), or the box and the camera's centre (3D), on the map."""
        if self.three_d:
            view = self.current_view()
            center = tuple(float(v) for v in self.viewer.camera.center[-2:])
            self.minimap.set_view(None if view is None else view.region, center)
        else:
            self.minimap.set_view(self.visible_region())

    def _load_map(self) -> None:
        """On its own thread: the coarse picture of the whole segment for the map."""
        try:
            rows, cols = self.segment.full_shape
            step = max(1.0, max(rows, cols) / MAP_PIXELS)
            level = int(np.clip(np.floor(np.log2(step) + 0.5), 0, self.source.num_levels - 1))
            view = View(self.segment.full_region(), step, level, (self.offsets[self._depth_index],))
            self._map = (self.source.load(self.source.plan(view)), "")
        except Exception as exc:  # e.g. the network: the map stays empty, the viewer works
            self._map = (None, f"no map: {type(exc).__name__}")
        if self._closed:
            return
        self._bridge.map_ready.emit()
        try:  # then the same, sharper, for the 3D backdrop
            step = max(1.0, max(rows, cols) / BACKDROP_PIXELS)
            level = int(np.clip(np.floor(np.log2(step) + 0.5), 0, self.source.num_levels - 1))
            view = View(self.segment.full_region(), step, level, (self._backdrop_offset,))
            self._backdrop = self.source.load(self.source.plan(view))
        except Exception:  # 3D then shows the box alone
            return
        if not self._closed:
            self._bridge.backdrop_ready.emit()

    def _show_map(self) -> None:
        frame, error = self._map
        if self._closed:
            return
        if frame is None:
            self.minimap.set_message(error)
            return
        name = next(iter(self.layers))
        values, on_surface = frame.values[name][0], frame.source[name] >= 0
        window = DisplayWindow.from_values(values[on_surface].astype(np.float32)) if on_surface.any() else None
        gray = np.zeros(values.shape, np.uint8) if window is None else window.to_uint8(values)
        gray[~on_surface] = 0
        self.minimap.set_image(gray, frame.plan.region)

    def _show_backdrop(self) -> None:
        frame = self._backdrop
        if self._closed or frame is None:
            return
        for name, layer in self.backdrops.items():
            values, on_surface = frame.values[name], frame.source[name] >= 0
            layer.data = values
            if on_surface.any():
                window = DisplayWindow.from_values(values[0][on_surface].astype(np.float32))
                layer.contrast_limits = (window.low, window.high)
        self._place_backdrops()

    def _place_backdrops(self) -> None:
        """Lay the backdrop sheets at the surface's depth; they show in 3D only."""
        frame = self._backdrop
        for layer in self.backdrops.values():
            if frame is not None:
                step = frame.plan.view.step
                scale = (1.0, step, step)
                translate = (self._backdrop_offset * self.depth_scale, frame.plan.region.row, frame.plan.region.col)
                if tuple(layer.scale) != scale:
                    layer.scale = scale
                if tuple(layer.translate) != translate:
                    layer.translate = translate
            layer.visible = self.three_d and frame is not None

    def current_view(self) -> View | None:
        """The view the camera is on now."""
        camera = self.viewer.camera
        center = tuple(float(v) for v in camera.center[-2:])
        common = dict(level=self.level, extent=self.segment.full_shape, snap=VIEW_SNAP)
        if self.three_d:
            if self._volume_side is None:
                self._volume_side = max_volume_side()
            return box_for_camera(
                center, camera.zoom, self._cell_size(), offsets=self.offsets,
                max_voxels=MAX_VOLUME_VOXELS, max_side=self._volume_side, step=self._box_step, **common,
            )
        return view_for_camera(
            center, camera.zoom, self._cell_size(), offsets=(self.offsets[self._depth_index],),
            margin=VIEW_MARGIN, **common,
        )

    def request(self) -> None:
        """Ask for the frame of the current view (the latest request wins)."""
        view = self.current_view()
        if view is not None:
            if len(view.offsets) > 1:
                self._box_step = view.step
            self._serial = self.loop.show(view)

    def _on_camera(self, *_) -> None:
        camera = self.viewer.camera
        self._cameras[self.viewer.dims.ndisplay] = (tuple(camera.center), float(camera.zoom))
        if self._fitting:
            return  # go_to asks once, when both centre and zoom are set
        self._moved = True
        self._update_map()
        self.request()

    def _poll_canvas(self) -> None:
        canvas = tuple(self.viewer._canvas_size)
        if canvas != self._canvas:
            self._canvas = canvas
            if not self._moved and not self.three_d:
                self.fit()  # the window got its size after the first fit: fit again
            else:
                self._update_map()
                self.request()

    def _on_depth(self, *_) -> None:
        if self.three_d or self._syncing:
            return
        point = self.viewer.dims.point[0]
        index = int(np.clip(round((point - self._depth_start) / self._depth_step), 0, len(self.offsets) - 1))
        if index != self._depth_index:
            self._depth_index = index
            self.request()

    def _set_depth_point(self) -> None:
        point = self._depth_start + self._depth_index * self._depth_step
        if self.viewer.dims.point[0] != point:
            self._syncing = True
            try:
                self.viewer.dims.set_point(0, point)
            finally:
                self._syncing = False

    def _before_ndisplay(self, *_) -> None:
        if self.frame is not None:
            self._show(self.frame)

    def _after_ndisplay(self, *_) -> None:
        three = self.three_d
        self.viewer.axes.visible = three
        for layer in self.layers.values():
            layer.bounding_box.visible = three
        self._place_backdrops()
        self._three_d_button.text = "back to 2D" if three else "3D view"
        # napari refits the camera when the display changes: keep the place and zoom.
        previous = self._cameras.get(2 if three else 3)
        if previous is not None:
            center, zoom = previous
            middle = (self.offsets[0] + self.offsets[-1]) / 2.0 * self.depth_scale if three else 0.0
            self._fitting = True
            try:
                self.viewer.camera.center = (middle, center[-2], center[-1])
                self.viewer.camera.zoom = zoom
            finally:
                self._fitting = False
        self._update_map()
        self.request()

    # -- frames -----------------------------------------------------------------------

    def _deliver(self, frame: Frame) -> None:
        """From the drawing thread: keep the newest frame and wake the GUI thread."""
        with self._latest_lock:
            self._latest = frame
        self._bridge.ready.emit()

    def _apply_latest(self) -> None:
        with self._latest_lock:
            frame, self._latest = self._latest, None
        if self._closed or frame is None or frame.serial < self._applied:
            return
        self._applied = frame.serial
        self.frame = frame
        try:
            self._show(frame)
        except RuntimeError:  # the window was closed under a frame on its way: Qt objects are gone
            self.close()

    def _show(self, frame: Frame) -> None:
        """Put ``frame`` on screen, in the form the current display needs."""
        plan = frame.plan
        step = plan.view.step
        layers = len(self.offsets)
        three = self.three_d
        stretch = self.depth_scale if three else 1.0
        depth_step, depth = self._depth_step, self._depth_start
        if len(plan.view.offsets) > 1:
            # A box: every layer it has (fewer and further apart when sampled coarsely).
            layers, index = len(plan.view.offsets), None
            depth_step, depth, _ = offset_axis(plan.view.offsets)
        elif three:
            # A 2D frame while in 3D (just switched): its one layer, as a one-layer
            # volume at its depth, not a mostly empty full stack.
            layers, index, depth = 1, 0, plan.view.offsets[0]
        else:
            index = self.offsets.index(plan.view.offsets[0])
        scale = (depth_step * stretch, step, step)
        translate = (depth * stretch, plan.region.row, plan.region.col)
        self._syncing = True
        try:
            for name, layer in self.layers.items():
                array = FrameArray(frame.values[name], layers, index)
                moved = tuple(layer.scale) != scale or tuple(layer.translate) != translate
                if not moved and isinstance(layer.data, FrameArray) and layer.data.replace(array):
                    layer.refresh(extent=False)  # same place and form: only the pixels changed
                    continue
                # Moving a layer makes napari redo its extents and slices: only when needed.
                if tuple(layer.scale) != scale:
                    layer.scale = scale
                if tuple(layer.translate) != translate:
                    layer.translate = translate
                layer.data = array
        finally:
            self._syncing = False
        if not three:
            self._set_depth_point()
        self._update_contrast(frame)
        self._update_status()

    # -- contrast ---------------------------------------------------------------------

    def _window_of(self, frame: Frame, percentiles=(0.5, 99.5)) -> DisplayWindow | None:
        name = next(iter(self.layers))
        values = frame.values[name][:, ::2, ::2]
        on_surface = frame.source[name][::2, ::2] >= 0
        # A box is drawn as a maximum along the depth: that is what its window must fit.
        sample = (values.max(axis=0) if values.shape[0] > 1 else values[0])[on_surface]
        if sample.size < 64:
            return None
        return DisplayWindow.from_values(sample.astype(np.float32), percentiles)

    def _apply_window(self, window: DisplayWindow) -> None:
        for layer in self.layers.values():
            layer.contrast_limits = (window.low, window.high)

    @staticmethod
    def _window_key(frame: Frame) -> tuple[int, bool]:
        """Windows are kept per level, apart for 2D frames and for boxes."""
        return frame.plan.target, len(frame.plan.view.offsets) > 1

    def _update_contrast(self, frame: Frame) -> None:
        """One window per level shown, taken once most of a frame is at that level."""
        if not self.auto_contrast:
            return
        target = self._window_key(frame)
        if target not in self._windows:
            window = self._window_of(frame)
            if window is None:
                return
            if frame.loaded >= 0.5 or not frame.loading:
                self._windows[target] = window
            elif self._windows:
                return  # keep the current window until this level has loaded enough
            self._apply_window(window)
        elif tuple(next(iter(self.layers.values())).contrast_limits) != (
            self._windows[target].low, self._windows[target].high
        ):
            self._apply_window(self._windows[target])

    def reset_contrast(self) -> DisplayWindow | None:
        """Set the contrast from what is on screen now."""
        if self.frame is None:
            return None
        window = self._window_of(self.frame)
        if window is not None:
            self._windows[self._window_key(self.frame)] = window
            self._apply_window(window)
        return window

    # -- dock panel and overlay -------------------------------------------------------

    def _build_controls(self) -> None:
        from magicgui.widgets import CheckBox, ComboBox, Container, FloatSpinBox, Label, PushButton

        volume = self.segment.volume
        choices = []
        for k in range(self.source.num_levels):
            z, y, x = volume.level(k).shape
            choices.append((f"{k}: CT {z}x{y}x{x}, 1 px = {2**k} vx", k))
        self._level_choice = ComboBox(label="level", choices=choices, value=self.level)
        self._level_choice.changed.connect(lambda value: value != self.level and self.set_level(value))
        self._three_d_button = PushButton(text="3D view")
        self._three_d_button.changed.connect(lambda *_: self.set_three_d(not self.three_d))
        self._stretch = FloatSpinBox(label="3D depth scale", value=self.depth_scale, min=1.0, max=16.0, step=1.0)
        self._stretch.changed.connect(lambda value: value != self.depth_scale and self.set_depth_scale(value))
        auto = CheckBox(text="contrast per level", value=self.auto_contrast)
        auto.changed.connect(lambda value: setattr(self, "auto_contrast", bool(value)))
        contrast = PushButton(text="contrast from view")
        contrast.changed.connect(lambda *_: self.reset_contrast())
        whole = PushButton(text="fit segment")
        whole.changed.connect(lambda *_: self.fit_segment())
        self._status = Label(value="")
        rows, cols = self.segment.full_shape
        about = Label(value=f"{self.segment.ref.name}\nsurface {rows}x{cols} px, {len(self.offsets)} depth layers")
        self.controls = Container(
            widgets=[about, self._level_choice, self._three_d_button, self._stretch, auto, contrast, whole,
                     self._status, Label(value=HELP)]
        )
        window = getattr(self.viewer, "window", None)
        if window is not None and hasattr(window, "add_dock_widget"):
            window.add_dock_widget(self.minimap, name="map", area="right")
            window.add_dock_widget(self.controls, name="surface verifier", area="right")

    def status(self) -> str:
        """What the current frame shows, one fact per line."""
        frame = self.frame
        if frame is None:
            return "loading..."
        plan = frame.plan
        if plan.overview:
            lines = [f"overview: level {plan.target}", f"zoom in to load level {plan.view.level}"]
        else:
            lines = [f"level {plan.target}"]
        if len(plan.view.offsets) > 1:
            box = f"{plan.shape[0]}x{plan.shape[1]}x{len(plan.view.offsets)}"
            whole = plan.view.region == self.segment.full_region()
            lines.append(f"3D: whole segment, {box}" if whole else f"3D box {box}")
        else:
            lines.append(f"offset {plan.view.offsets[0]:+g} vx")
        if frame.loading:
            lines.append(f"loading {int(frame.loaded * 100)}%")
        elif frame.loaded < 0.999:
            lines.append(f"{int(frame.loaded * 100)}% loaded")
        if frame.error:
            lines.append(frame.error)
        return "\n".join(lines)

    def _update_status(self) -> None:
        text = self.status()
        self._status.value = text
        self.viewer.text_overlay.text = "\n".join(t for t in (text, self._cursor_text) if t)

    def describe(self, row: float, col: float, offset: float) -> str:
        """Pixel and XYZ volume position of a point of the flattened view."""
        text = f"row {row:.0f}  col {col:.0f}"
        surface = self.segment.surface
        sy, sx = surface.scale
        rows = np.array([[row * sy]], np.float32)
        cols = np.array([[col * sx]], np.float32)
        xyz, ok, normals = surface.points_at(rows, cols, normals=True)[:3]
        if bool(np.asarray(ok)[0, 0]):
            point = np.asarray(xyz)[0, 0] + offset * np.asarray(normals)[0, 0]
            text += "  xyz ({:.1f}, {:.1f}, {:.1f})".format(*point)
        return text

    def _on_mouse_move(self, viewer, _event) -> None:
        if self.three_d:
            self._cursor_text = ""
            return
        position = viewer.cursor.position
        if len(position) < 3:
            return
        self._cursor_text = self.describe(position[-2], position[-1], self.offsets[self._depth_index])
        self._update_status()

    def run(self) -> None:
        try:
            napari.run()
        finally:
            self.close()
