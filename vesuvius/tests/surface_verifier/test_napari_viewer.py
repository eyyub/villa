"""The napari viewer, headless (skipped without the 'gui' extra)."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
napari = pytest.importorskip("napari")

from qtpy.QtCore import QPoint, Qt  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402
from vc_reader import tifxyz  # noqa: E402

from vesuvius.surface_verifier import Region, RenderSettings, extract_patch, open_local_segment  # noqa: E402
from vesuvius.surface_verifier import viewer as viewer_module  # noqa: E402
from vesuvius.surface_verifier.minimap import MARK_COLOR, MIN_MARK, MiniMap  # noqa: E402
from vesuvius.surface_verifier.viewer import FrameArray, SegmentViewer, offset_axis, use_gpu_on_wsl  # noqa: E402

from .test_data_render import SPACING, expected, plane_xyz, volume_path  # noqa: E402,F401

OFFSETS = (-4.0, 0.0, 4.0)


@pytest.fixture
def segment(tmp_path, volume_path):  # noqa: F811
    path = tmp_path / "plane.tifxyz"
    tifxyz.write(path, tifxyz.Surface(plane_xyz(), scale=(1 / SPACING, 1 / SPACING)))
    with open_local_segment(path, volume_path) as seg:
        yield seg


@pytest.fixture
def make_viewer(segment):
    viewers = []

    def make(**kw):
        viewer = SegmentViewer(segment, kw.pop("settings", RenderSettings(offsets=OFFSETS)), show=False, **kw)
        viewers.append(viewer)
        return viewer

    yield make
    for viewer in viewers:
        viewer.close()
        viewer.viewer.close()


def settle(viewer, done=lambda frame: True, timeout=20.0):
    """Run the Qt loop until the viewer shows a final frame of its latest request that ``done`` accepts."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        frame = viewer.frame
        if frame is not None and frame.serial == viewer._serial and not frame.loading and done(frame):
            return frame
        time.sleep(0.01)
    raise AssertionError(f"viewer did not settle: {viewer.status()}")


def pixel(viewer, name, row, col, layer=None):
    """The displayed value at a surface pixel, read the way napari reads the layer."""
    frame = viewer.frame
    i = int(round((row - frame.plan.region.row) / frame.plan.view.step))
    j = int(round((col - frame.plan.region.col) / frame.plan.view.step))
    index = viewer.depth_index if layer is None else layer
    return viewer.layers[name].data[index, i, j]


def test_offset_axis():
    assert offset_axis((-4.0, 0.0, 4.0)) == (4.0, -4.0, "offset (vx)")
    assert offset_axis((0.0, 1.0, 5.0)) == (1.0, 0.0, "layer")
    assert offset_axis((2.0,)) == (1.0, 2.0, "offset (vx)")


def test_frame_array_serves_the_latest_frame():
    plane = np.arange(12, dtype=np.uint8).reshape(1, 3, 4)
    flat = FrameArray(plane, 5, index=2)
    assert flat.shape == (5, 3, 4) and flat.ndim == 3 and len(flat) == 5
    # Whichever layer the slider is on, the drawn plane is what shows.
    assert np.array_equal(flat[0], plane[0]) and np.array_equal(flat[4, 1:, ::2], plane[0][1:, ::2])
    stack = np.asarray(flat)
    assert stack.shape == (5, 3, 4) and np.array_equal(stack[2], plane[0]) and not stack[[0, 1, 3, 4]].any()
    with pytest.raises(IndexError):
        flat[5]
    volume = np.arange(60, dtype=np.uint8).reshape(5, 3, 4)
    full = FrameArray(volume, 5)
    assert np.array_equal(full[3], volume[3]) and np.array_equal(full[:, 1, :], volume[:, 1, :])
    # In-place update only between arrays of the same form.
    assert flat.replace(FrameArray(plane + 1, 5, index=3)) and flat.index == 3 and flat[0][0, 0] == 1
    assert not flat.replace(full) and not full.replace(FrameArray(np.zeros((5, 2, 2), np.uint8), 5))
    with pytest.raises(ValueError):
        FrameArray(np.zeros((2, 3, 4), np.uint8), 5)


def test_gpu_switch_leaves_other_setups_alone(monkeypatch):
    monkeypatch.setenv("GALLIUM_DRIVER", "llvmpipe")
    assert use_gpu_on_wsl() is False and os.environ["GALLIUM_DRIVER"] == "llvmpipe"
    monkeypatch.delenv("GALLIUM_DRIVER")
    monkeypatch.setattr(viewer_module.sys, "platform", "darwin")
    assert use_gpu_on_wsl() is False and "GALLIUM_DRIVER" not in os.environ


def test_viewer_draws_the_view_at_level_0(make_viewer):
    viewer = make_viewer()
    frame = settle(viewer)
    assert frame.complete and frame.plan.target == 0 and not frame.plan.overview
    assert viewer.status() == "level 0\noffset +0 vx"
    layer = viewer.layers["original"]
    assert layer.data.shape[0] == 3 and layer.data.dtype == np.uint8
    assert viewer.viewer.dims.axis_labels == ("offset (vx)", "row", "col")
    assert viewer.depth_index == 1 and viewer.viewer.dims.point[0] == 0.0
    assert pixel(viewer, "original", 20, 12) == expected(0.0)
    # The frame sits at its place in full-resolution surface pixels.
    assert tuple(layer.translate)[1:] == (frame.plan.region.row, frame.plan.region.col)
    assert tuple(layer.scale) == (4.0, frame.plan.view.step, frame.plan.view.step)
    assert "xyz (34.0, 20.0, 28.0)" in viewer.describe(20.0, 12.0, 4.0)


def test_view_is_refitted_until_the_user_moves_the_camera(make_viewer, segment):
    viewer = make_viewer()
    settle(viewer)
    camera = viewer.viewer.camera
    # The window got its real size after the first fit: fit again.
    viewer.viewer._canvas_size = (300, 400)
    viewer._poll_canvas()
    rows, cols = segment.full_shape
    assert camera.zoom == pytest.approx(0.95 * min(300 / rows, 400 / cols))
    assert tuple(camera.center)[-2:] == (rows / 2, cols / 2)
    camera.zoom = 3.0  # the user zooms: later resizes keep their view
    viewer.viewer._canvas_size = (600, 800)
    viewer._poll_canvas()
    assert camera.zoom == 3.0
    viewer.fit_segment()
    assert camera.zoom == pytest.approx(0.95 * min(600 / rows, 800 / cols))
    opened = make_viewer(region=Region(8, 8, 16, 16))
    assert tuple(opened.viewer.camera.center)[-2:] == (16.0, 16.0)


def test_depth_follows_the_slider(make_viewer):
    viewer = make_viewer()
    settle(viewer)
    viewer.set_depth_index(2)
    frame = settle(viewer, lambda f: f.plan.view.offsets == (4.0,))
    assert viewer.viewer.dims.point[0] == 4.0 and pixel(viewer, "original", 20, 12) == expected(4.0)
    assert "offset +4 vx" in viewer.status() and frame.complete
    viewer.viewer.dims.set_point(0, -4.0)  # as napari's slider would
    settle(viewer, lambda f: f.plan.view.offsets == (-4.0,))
    assert viewer.depth_index == 0 and pixel(viewer, "original", 20, 12) == expected(-4.0)


def test_level_is_chosen_explicitly_and_zoom_never_changes_it(make_viewer):
    viewer = make_viewer()
    settle(viewer)
    viewer._level_choice.value = 2  # as the dock's combo box would
    frame = settle(viewer, lambda f: f.plan.view.level == 2)
    assert viewer.level == 2 and frame.plan.target == 2 and frame.plan.view.step == 4.0
    assert pixel(viewer, "original", 20, 12) == expected(0.0)
    for zoom in (2.0, 40.0):
        viewer.viewer.camera.zoom = zoom
        frame = settle(viewer)
        assert frame.plan.target == 2 and frame.plan.view.step == 4.0
    viewer.set_level(0)
    assert settle(viewer, lambda f: f.plan.view.level == 0).plan.target == 0 and viewer._level_choice.value == 0
    with pytest.raises(ValueError):
        viewer.set_level(3)
    assert make_viewer(level=1).level == 1


def test_3d_shows_every_layer_and_2d_comes_back_where_it_was(make_viewer):
    viewer = make_viewer()
    viewer.set_depth_index(2)
    settle(viewer, lambda f: f.plan.view.offsets == (4.0,))
    viewer.set_three_d(True)
    frame = settle(viewer, lambda f: len(f.plan.view.offsets) == 3)
    layer = viewer.layers["original"]
    assert viewer.three_d and layer.data.shape[0] == 3 and layer.data.index is None
    assert "3D: whole segment, 52x52x3" in viewer.status() and frame.complete
    for index, offset in enumerate(OFFSETS):
        assert pixel(viewer, "original", 20, 12, layer=index) == expected(offset)
    assert viewer.viewer.axes.visible and layer.bounding_box.visible
    viewer.set_depth_scale(4.0)
    assert tuple(layer.scale)[0] == 16.0 and tuple(layer.translate)[0] == -16.0
    assert viewer._stretch.value == 4.0
    viewer.set_three_d(False)
    settle(viewer, lambda f: f.plan.view.offsets == (4.0,))
    assert viewer.depth_index == 2 and viewer.viewer.dims.point[0] == 4.0
    assert tuple(layer.scale)[0] == 4.0 and pixel(viewer, "original", 20, 12) == expected(4.0)
    assert not viewer.viewer.axes.visible


def test_3d_box_is_kept_when_zooming_in_and_grows_to_the_whole_segment(make_viewer, monkeypatch, segment):
    monkeypatch.setattr(viewer_module, "MAX_VOLUME_VOXELS", 3 * 16 * 16)  # too few for the segment at level 0
    monkeypatch.setattr(viewer_module, "VIEW_SNAP", 4)
    viewer = make_viewer()
    settle(viewer)
    camera = viewer.viewer.camera
    viewer.set_three_d(True)
    camera.center = (0, 24, 24)
    camera.zoom = 4.0
    frame = settle(viewer, lambda f: len(f.plan.view.offsets) == 3 and f.plan.view.step == 1.0)
    box = frame.plan.view
    assert "3D box" in viewer.status() and frame.plan.target == 0
    assert box.region != segment.full_region() and box.region.height * box.region.width <= 16 * 16 + 1e-6
    r0, c0, r1, c1 = box.region.bounds
    assert ((r0 + r1) / 2, (c0 + c1) / 2) == (24, 24)
    # Zooming in magnifies the box: the same box, no new request.
    serial = viewer._serial
    camera.zoom = 30.0
    assert viewer.current_view() == box and viewer._serial == serial
    # Zoomed out, the box is coarser and reaches further: here the whole segment.
    camera.zoom = 0.2
    frame = settle(viewer, lambda f: f.plan.view.step == 4.0)
    assert frame.plan.view.region == segment.full_region() and frame.plan.target == 2
    assert "3D: whole segment, 13x13x3" in viewer.status()
    assert pixel(viewer, "original", 20, 12, layer=1) == expected(0.0)
    # Then moving the camera asks for nothing new.
    serial = viewer._serial
    viewer.center_on(40.0, 10.0)
    assert viewer._serial == serial
    # A level that fits whole at its own step: the map's mark follows the level at once.
    camera.zoom = 4.0
    assert viewer.minimap.view != segment.full_region()
    viewer.set_level(2)
    assert viewer.minimap.view == segment.full_region()


def test_3d_has_the_whole_segment_as_a_backdrop(make_viewer):
    viewer = make_viewer()
    settle(viewer)
    backdrop, layer = viewer.backdrops["original"], viewer.layers["original"]
    deadline = time.monotonic() + 20
    while backdrop.data.shape != (1, 52, 52) and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert backdrop.data.shape == (1, 52, 52) and backdrop.data[0, 20, 12] == expected(0.0)
    assert tuple(backdrop.scale) == (1.0, 1.0, 1.0) and tuple(backdrop.translate) == (0.0, 0.0, 0.0)
    assert tuple(backdrop.contrast_limits) == (expected(0.0), expected(0.0) + 1.0)
    # Under the frames, and only in 3D.
    layers = list(viewer.viewer.layers)
    assert layers.index(backdrop) < layers.index(layer) and not backdrop.visible
    viewer.set_three_d(True)
    assert backdrop.visible
    viewer.set_three_d(False)
    assert not backdrop.visible


def test_pan_moves_over_the_surface_in_2d_and_3d(make_viewer):
    viewer = make_viewer()
    settle(viewer)
    camera = viewer.viewer.camera
    camera.zoom = 10.0
    camera.center = (0, 26, 26)
    viewer.pan(20, 0)  # screen pixels to the right: the columns
    assert tuple(camera.center)[-2:] == pytest.approx((26, 28))
    viewer.pan(0, 30)  # up: towards row 0
    assert tuple(camera.center)[-2:] == pytest.approx((23, 28))
    viewer.pan(-10000, 0)  # not past the segment
    assert tuple(camera.center)[-2:] == pytest.approx((23, 0))

    viewer.set_three_d(True)
    camera.center = (0, 26, 26)
    camera.zoom = 10.0
    camera.angles = (0, -40, 115)
    to_right, to_up = viewer._screen_axes()
    viewer.pan(15, -25)
    depth, row, col = camera.center
    move = np.array([row - 26, col - 26])
    assert depth == 0  # on the surface plane, whatever the angle
    assert (move @ to_right * 10, move @ to_up * 10) == pytest.approx((15, -25))  # as asked, on screen
    # Edge-on, "up" is ahead: along the view direction.
    camera.set_view_direction((0, 1, 0), up_direction=(1, 0, 0))
    camera.center = (0, 26, 26)
    ahead = np.asarray(camera.view_direction)[1:]
    viewer.pan(0, 10)
    assert camera.center[0] == 0 and np.array(camera.center[1:]) - 26 == pytest.approx(ahead / np.linalg.norm(ahead))


def test_pan_keys_and_middle_drag(make_viewer):
    viewer = make_viewer()
    settle(viewer)
    camera = viewer.viewer.camera
    camera.zoom = 10.0
    camera.center = (0, 26, 26)
    # A held key moves the view at a steady pace until it is released.
    hold = viewer._pan_key("D")(viewer.viewer)
    next(hold)
    assert viewer._held == {"D"} and viewer._pan_timer.isActive()
    viewer._pan_time -= 0.05
    viewer._pan_tick()
    distance = viewer_module.PAN_SPEED * min(viewer._cell_size()) * 0.05 / 10.0
    assert camera.center[-2] == 26 and camera.center[-1] == pytest.approx(26 + distance, rel=0.2)
    next(hold, None)
    viewer._pan_tick()
    assert not viewer._held and not viewer._pan_timer.isActive()
    # Keys held when the window loses the keyboard are let go.
    next(viewer._pan_key("W")(viewer.viewer))
    viewer._release_pan_keys()
    assert not viewer._held

    class Event:
        button, type, pos = 3, "mouse_press", (100.0, 100.0)

    camera.center = (0, 26, 26)
    event = Event()
    drag = viewer._on_drag(viewer.viewer, event)
    next(drag)
    event.type, event.pos = "mouse_move", (130.0, 80.0)  # 30 right and 20 up: the surface follows
    next(drag)
    assert tuple(camera.center)[-2:] == pytest.approx((28, 23))
    event.type = "mouse_release"
    assert next(drag, None) is None
    event.button, event.type = 1, "mouse_press"  # other buttons are napari's
    assert list(viewer._on_drag(viewer.viewer, event)) == []


def test_panels_side_by_side_share_camera_and_contrast(make_viewer, segment):
    patch = extract_patch(segment.surface, Region(8, 8, 32, 32), margin_cells=2)
    moved = patch.with_geometry(xyz=patch.xyz + np.array([3.0, 0.0, 0.0], np.float32))
    viewer = make_viewer(panels={"original": segment.surface, "moved": moved}, region=Region(8, 8, 32, 32))
    settle(viewer)
    assert viewer.viewer.grid.enabled
    assert pixel(viewer, "original", 20, 20) == expected(0.0) and pixel(viewer, "moved", 20, 20) == expected(3.0)
    a, b = viewer.layers["original"], viewer.layers["moved"]
    assert tuple(a.contrast_limits) == tuple(b.contrast_limits)
    assert tuple(a.translate) == tuple(b.translate) and a.data.shape == b.data.shape


def test_contrast_is_kept_per_level(make_viewer):
    viewer = make_viewer()
    settle(viewer)
    layer = viewer.layers["original"]
    # The plane is constant at offset 0 (a constant gets a 1-wide window).
    assert tuple(layer.contrast_limits) == (expected(0.0), expected(0.0) + 1.0)
    layer.contrast_limits = (0.0, 255.0)
    viewer.set_level(1)
    settle(viewer, lambda f: f.plan.view.level == 1)
    assert tuple(layer.contrast_limits) == (expected(0.0), expected(0.0) + 1.0)  # a new level: its own window
    viewer.auto_contrast = False
    layer.contrast_limits = (0.0, 255.0)
    viewer.set_level(0)
    settle(viewer, lambda f: f.plan.view.level == 0)
    assert tuple(layer.contrast_limits) == (0.0, 255.0)
    assert viewer.reset_contrast().low == expected(0.0)


def test_minimap_places_the_view_and_picks_positions():
    QApplication.instance() or QApplication([])
    widget = MiniMap(Region(0, 0, 1000, 2000))  # twice as wide as tall
    widget.resize(200, 200)
    rect = widget.map_rect()  # in proportion, centred: 200 x 100, 50 from the top
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (0.0, 50.0, 200.0, 100.0)
    assert widget.to_widget(500, 1000) == (100.0, 100.0)
    assert widget.to_surface(100.0, 100.0) == (500.0, 1000.0)
    assert widget.to_surface(-30.0, 500.0) == (1000.0, 0.0)  # clamped to the segment
    widget.set_view(Region(250, 500, 500, 1000))
    mark = widget.mark_rect()
    assert (mark.x(), mark.y(), mark.width(), mark.height()) == (50.0, 75.0, 100.0, 50.0)
    widget.set_view(Region(500, 1000, 4, 4))  # zoomed far in: still a visible mark, on the spot
    mark = widget.mark_rect()
    assert mark.width() == MIN_MARK and (mark.center().x(), mark.center().y()) == pytest.approx((100.2, 100.2))
    # The cross is at the rectangle's centre, or at a given focus kept on the map.
    assert (widget.cross_point().x(), widget.cross_point().y()) == pytest.approx((100.2, 100.2))
    widget.set_view(Region(250, 500, 500, 1000), focus=(300, 1800))
    assert (widget.cross_point().x(), widget.cross_point().y()) == (180.0, 80.0)
    widget.set_view(Region(250, 500, 500, 1000), focus=(5000, -10))
    assert (widget.cross_point().x(), widget.cross_point().y()) == (0.0, 150.0)
    widget.set_image(np.full((50, 100), 200, np.uint8), Region(0, 0, 1000, 2000))
    widget.set_view(Region(250, 500, 500, 1000))
    picture = widget.grab().toImage()
    assert picture.pixelColor(80, 90).red() == 200  # the map's picture
    assert picture.pixelColor(100, 100).name() == MARK_COLOR  # the cross at the view's centre
    assert picture.pixelColor(50, 100).name() == MARK_COLOR  # the view's left edge
    assert picture.pixelColor(100, 20).red() < 40  # outside the segment
    picked = []
    widget.picked.connect(lambda row, col: picked.append((row, col)))
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=QPoint(150, 75))
    assert picked == [(250.0, 1500.0)]


def test_minimap_follows_the_view_and_moves_it(make_viewer, segment):
    viewer = make_viewer()
    settle(viewer)
    deadline = time.monotonic() + 20
    while viewer.minimap._image is None and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert viewer.minimap._image is not None and viewer.minimap.message == ""
    assert viewer.minimap.extent == segment.full_region()
    # Fitted to the whole segment: the mark is the whole map.
    assert viewer.minimap.view.bounds == (0, 0, 52, 52)
    camera = viewer.viewer.camera
    camera.zoom = 40.0
    camera.center = (0, 20, 30)
    height, width = viewer._cell_size()
    assert viewer.minimap.view.bounds == pytest.approx(
        (20 - height / 80, 30 - width / 80, 20 + height / 80, 30 + width / 80)
    )
    viewer.minimap.picked.emit(12.0, 40.0)  # a click on the map
    assert tuple(camera.center)[-2:] == (12.0, 40.0) and camera.zoom == 40.0
    assert viewer.minimap.view.bounds[0] == pytest.approx(12 - height / 80)
    assert viewer.minimap.focus is None
    # In 3D the mark is the box being rendered with the camera's centre, and a pick keeps
    # the depth of the camera.
    viewer.set_three_d(True)
    frame = settle(viewer, lambda f: len(f.plan.view.offsets) == 3)
    assert viewer.minimap.view == viewer.current_view().region and viewer.minimap.focus == (12.0, 40.0)
    assert viewer.minimap.view.bounds == pytest.approx(frame.plan.region.bounds, abs=1.0)
    depth = camera.center[0]
    viewer.minimap.picked.emit(30.0, 20.0)
    assert tuple(camera.center) == (depth, 30.0, 20.0) and viewer.minimap.focus == (30.0, 20.0)


def test_close_stops_the_loop(make_viewer):
    viewer = make_viewer()
    settle(viewer)
    viewer.close()
    assert not any(thread.is_alive() for thread in viewer.loop._threads)
    viewer._apply_latest()  # a frame on its way after closing is ignored
    viewer.close()
