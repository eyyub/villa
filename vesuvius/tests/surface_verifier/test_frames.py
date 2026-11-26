"""Progressive frames against the synthetic plane/volume of test_data_render."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from vc_reader import tifxyz

from vesuvius.surface_verifier import Region, extract_patch, open_local_segment
from vesuvius.surface_verifier.frames import (
    LEVEL_MISSING,
    LEVEL_NONE,
    FrameLoop,
    FrameSource,
    View,
    box_for_camera,
    thin_offsets,
    view_for_camera,
)

from .test_data_render import SPACING, expected, plane_xyz, volume_path  # noqa: F401

OFFSETS = (-4.0, 0.0, 4.0)
WHOLE = Region(0, 0, 52, 52)  # the plane's vertices cover full-resolution pixels 0..48


@pytest.fixture
def segment(tmp_path, volume_path):  # noqa: F811
    path = tmp_path / "plane.tifxyz"
    tifxyz.write(path, tifxyz.Surface(plane_xyz(), scale=(1 / SPACING, 1 / SPACING)))
    with open_local_segment(path, volume_path) as seg:
        yield seg


def make_source(segment, **kw):
    return FrameSource(segment.volume, {"original": segment.surface}, **kw)


class Collector:
    """Frames of a loop, and an event set when one is final (nothing left to read)."""

    def __init__(self):
        self.frames = []
        self.final = threading.Event()

    def __call__(self, frame):
        self.frames.append(frame)
        if not frame.loading:
            self.final.set()

    def wait_for(self, serial, timeout=20.0):
        deadline = threading.Event()
        timer = threading.Timer(timeout, deadline.set)
        timer.start()
        try:
            while not deadline.is_set():
                self.final.wait(0.05)
                self.final.clear()
                done = [f for f in self.frames if f.serial == serial and not f.loading]
                if done:
                    return done[-1]
        finally:
            timer.cancel()
        raise AssertionError(f"no final frame for serial {serial}")


# -- camera to view -------------------------------------------------------------------


def test_view_follows_the_camera_at_screen_resolution():
    common = dict(offsets=(0.0,), extent=(1000, 1000))
    view = view_for_camera((100, 200), 1.0, (60, 80), level=0, **common)
    assert view.region.bounds == (70, 160, 130, 240) and view.step == 1.0 and view.level == 0
    # Zoomed in past the level's own pixels: they are magnified, not resampled.
    close = view_for_camera((100, 200), 4.0, (60, 80), level=1, **common)
    assert close.step == 2.0 and close.region.bounds == (92.5, 190, 107.5, 210)
    # Zoomed out: about one sample per screen pixel, on a quarter-octave ladder.
    far = view_for_camera((500, 500), 0.3, (60, 80), level=0, **common)
    assert far.step == pytest.approx(2.0**1.5) and far.step <= 1 / 0.3
    wide = view_for_camera((100, 200), 1.0, (60, 80), level=0, margin=0.5, **common)
    assert wide.region.bounds == (40, 120, 160, 280)


def test_view_is_clipped_to_the_segment():
    common = dict(level=0, offsets=(0.0,), extent=(100, 100))
    assert view_for_camera((10, 95), 1.0, (60, 80), **common).region.bounds == (0, 55, 40, 100)
    assert view_for_camera((500, 500), 1.0, (60, 80), **common) is None
    assert view_for_camera((50, 50), 0.0, (60, 80), **common) is None


def test_snapped_views_ignore_small_camera_moves():
    common = dict(level=0, offsets=(0.0,), extent=(1000, 1000), snap=32)
    view = view_for_camera((100, 200), 1.0, (60, 80), **common)
    assert view.region.bounds == (64, 160, 160, 256)  # edges moved outwards to multiples of 32
    assert view_for_camera((105, 205), 1.0, (60, 80), **common) == view
    assert view_for_camera((140, 205), 1.0, (60, 80), **common) != view


def test_offsets_are_thinned_to_the_step():
    full = tuple(float(o) for o in range(-32, 33))
    assert thin_offsets(full, 1.0) == full
    assert thin_offsets(full, 8.0) == tuple(float(o) for o in range(-32, 33, 8))
    assert thin_offsets(full, 32.0) == (-32.0, 0.0, 32.0)
    # The layer nearest the surface is kept, wherever it is in the list.
    assert thin_offsets(tuple(float(o) for o in range(-5, 5)), 4.0) == (-4.0, 0.0, 4.0)
    # Already as coarse as the step, uneven, or too few to thin: unchanged.
    assert thin_offsets((-3.0, 0.0, 3.0), 2.0) == (-3.0, 0.0, 3.0)
    assert thin_offsets((0.0, 1.0, 5.0), 4.0) == (0.0, 1.0, 5.0)
    assert thin_offsets((0.0,), 8.0) == (0.0,)


BOX_OFFSETS = tuple(float(o) for o in range(-8, 9))  # 17 layers
BOX = dict(level=0, offsets=BOX_OFFSETS, extent=(4000, 4000), max_voxels=17 * 100 * 200, max_side=400, snap=8)
CANVAS = (300, 600)


def test_a_box_is_sized_by_its_budget_not_by_the_zoom():
    box = box_for_camera((2003, 1998), 1.0, CANVAS, **BOX)
    # All 17 layers at the level's own step: 100 x 200 pixels of them, in the canvas's
    # proportions, around the centre on the snap grid.
    assert box.step == 1.0 and box.offsets == BOX_OFFSETS
    assert box.region.bounds == (1950, 1900, 2050, 2100)
    # Zooming in magnifies the box; it is neither cropped nor moved.
    assert box_for_camera((2003, 1998), 8.0, CANVAS, **BOX) == box
    assert box_for_camera((2001, 2002), 1.3, CANVAS, **BOX) == box
    assert box_for_camera((2010, 1998), 1.0, CANVAS, **BOX).region.bounds == (1958, 1900, 2058, 2100)
    # Clipped to the segment, and nothing past it.
    assert box_for_camera((10, 2000), 1.0, CANVAS, **BOX).region.bounds == (0, 1900, 58, 2100)
    assert box_for_camera((-500, 2000), 1.0, CANVAS, **BOX) is None
    assert box_for_camera((2000, 2000), 0.0, CANVAS, **BOX) is None
    # No more than the texture limit a side.
    side = box_for_camera((2000, 2000), 1.0, CANVAS, **{**BOX, "max_voxels": 10**9, "max_side": 64})
    assert (side.region.height, side.region.width) == (64, 64)


def test_zoomed_out_boxes_are_coarser_and_reach_further():
    near = box_for_camera((2000, 2000), 1.0, CANVAS, **BOX)
    far = box_for_camera((2000, 2000), 0.5, CANVAS, **BOX)
    # Twice the step, every second layer: more pixels for the same voxels.
    assert far.step == 2.0 and far.offsets == BOX_OFFSETS[::2]
    pixels = far.region.height * far.region.width / far.step**2
    assert pixels * len(far.offsets) <= BOX["max_voxels"] + 1e-6
    assert far.region.height > 2 * near.region.height and far.region.width > 2 * near.region.width
    # The step is kept until the zoom has clearly left it, in both directions.
    assert box_for_camera((2000, 2000), 0.65, CANVAS, **BOX).step == 2.0
    assert box_for_camera((2000, 2000), 0.65, CANVAS, step=1.0, **BOX) == near
    assert box_for_camera((2000, 2000), 0.5, CANVAS, step=1.0, **BOX) == far
    assert box_for_camera((2000, 2000), 0.8, CANVAS, step=2.0, **BOX) == far
    assert box_for_camera((2000, 2000), 1.0, CANVAS, step=2.0, **BOX) == near
    # A step of another level is not kept.
    assert box_for_camera((2000, 2000), 1.0, CANVAS, step=1.0, **{**BOX, "level": 1}).step == 2.0


def test_the_box_is_the_whole_segment_once_it_fits():
    # 4000 pixels every 16 are 250 a side (the limit is 400), one layer deep.
    whole = box_for_camera((2000, 2000), 0.05, CANVAS, **BOX)
    assert whole.region == Region(0, 0, 4000, 4000) and whole.step == 16.0 and whole.offsets == (0.0,)
    # Then the camera no longer matters: not its place, not a further zoom out.
    assert box_for_camera((100, 3900), 0.001, CANVAS, **BOX) == whole
    assert box_for_camera((2000, 2000), 0.1, CANVAS, step=16.0, **BOX) == whole
    assert box_for_camera((2000, 2000), 0.12, CANVAS, step=16.0, **BOX).step == 8.0
    # A level that fits whole at its own step is whole at every zoom.
    coarse = {**BOX, "level": 4}
    assert box_for_camera((2000, 2000), 0.05, CANVAS, **coarse) == box_for_camera((300, 900), 9.0, CANVAS, **coarse)
    assert box_for_camera((2000, 2000), 9.0, CANVAS, **coarse).region == Region(0, 0, 4000, 4000)


# -- plans ----------------------------------------------------------------------------


def test_plan_snaps_to_the_step_grid_and_lists_fallback_levels(segment):
    source = make_source(segment)
    plan = source.plan(View(Region(3.3, 5.7, 20, 20), 2.0, 1))
    assert plan.region.bounds == (2, 4, 24, 26) and plan.shape == (11, 11)
    assert plan.target == 1 and not plan.overview
    whole = source.plan(View(WHOLE, 1.0, 0, OFFSETS))
    assert whole.shape == (52, 52) and whole.levels == (0, 1, 2)
    with pytest.raises(ValueError):
        source.plan(View(WHOLE, 1.0, 3))
    with pytest.raises(ValueError):
        source.plan(View(WHOLE, 0.0, 0))


def test_views_too_large_for_their_level_become_overviews(segment):
    source = make_source(segment, max_level_pixels=1000)
    # 52x52 level-0 pixels at 4 surface pixels per frame pixel: level 2 matches the step.
    plan = source.plan(View(WHOLE, 4.0, 0))
    assert plan.overview and plan.target == 2 and plan.shape == (13, 13)
    # Level 2 chosen: 13x13 of its pixels, within the budget.
    assert not source.plan(View(WHOLE, 4.0, 2)).overview
    # At the level's own step there is no coarser level worth reading.
    assert not source.plan(View(WHOLE, 1.0, 0)).overview


def test_boxes_are_drawn_from_the_level_matching_their_step(segment):
    source = make_source(segment)
    box = source.plan(View(WHOLE, 2.0, 0, OFFSETS))
    assert box.overview and box.target == 1
    assert not source.plan(View(WHOLE, 1.0, 0, OFFSETS)).overview
    assert not source.plan(View(WHOLE, 2.0, 1, OFFSETS)).overview
    # One depth at that step is small enough to read at the chosen level.
    assert source.plan(View(WHOLE, 2.0, 0)).target == 0


# -- drawing and loading ----------------------------------------------------------------


def test_cold_frames_are_empty_and_loaded_frames_exact(segment):
    source = make_source(segment)
    plan = source.plan(View(WHOLE, 1.0, 0, OFFSETS))
    cold = source.render(plan)
    assert not cold.complete and cold.loaded == 0.0
    assert set(np.unique(cold.source["original"])) <= {LEVEL_MISSING, LEVEL_NONE}
    assert cold.values["original"].dtype == np.uint8 and not cold.values["original"].any()

    frame = source.load(plan)
    assert frame.complete and frame.loaded == 1.0
    values, origin = frame.values["original"], frame.source["original"]
    assert values.shape == (3, 52, 52) and values.dtype == np.uint8
    assert (origin[:49, :49] == 0).all() and (origin[50:, :] == LEVEL_NONE).all()
    for layer, offset in zip(values, OFFSETS):
        assert (layer[:49, :49] == expected(offset)).all()
        assert not layer[50:, :].any()  # no surface: 0
    # Now cached: drawing alone gives the same frame.
    again = source.render(plan)
    assert again.complete and np.array_equal(again.values["original"], values)


def test_coarser_levels_stand_in_until_the_target_is_loaded(segment):
    source = make_source(segment)
    plan = source.plan(View(WHOLE, 1.0, 0))
    source.load_preview(plan)
    preview = source.render(plan)
    assert not preview.complete and preview.loaded == 0.0
    origin = preview.source["original"]
    assert (origin[:49, :49] == 2).all()  # index into plan.levels: the coarsest
    # The volume is linear, so the stand-in has the right values.
    assert (preview.values["original"][0][4:44, 4:44] == expected(0.0)).all()


def test_blocks_run_from_the_centre_and_skip_what_is_drawn(segment):
    source = make_source(segment)
    plan = source.plan(View(Region(0, 0, 64, 64), 1.0, 0))
    blocks = source.blocks(plan, size=16)
    central = {(16, 16, 32, 32), (16, 32, 32, 48), (32, 16, 48, 32), (32, 32, 48, 48)}
    assert len(blocks) == 16 and {block.bounds for block in blocks[:4]} == central
    source.load_block(plan, blocks[0], exact=True)
    frame = source.render(plan)
    assert 0.0 < frame.loaded < 1.0
    remaining = source.blocks(plan, frame, size=16)
    assert blocks[0] not in remaining and len(remaining) < len(blocks)
    # Blocks without a surface point need no read: a view past the plane's last vertex.
    beyond = source.plan(View(Region(0, 64, 48, 32), 1.0, 0))
    assert source.blocks(beyond, source.render(beyond), size=16) == []


def test_sparse_discovery_then_the_exact_pass_load_a_3d_box(segment):
    source = make_source(segment)
    offsets = tuple(float(o) for o in range(-20, 21))
    plan = source.plan(View(WHOLE, 1.0, 0, offsets))
    for block in source.blocks(plan, size=32):
        source.load_block(plan, block)  # sparse: a few samples per chunk, a few depths
    source.load_block(plan, plan.region, exact=True)
    frame = source.render(plan)
    assert frame.complete and frame.values["original"].shape == (41, 52, 52)
    for layer, offset in zip(frame.values["original"], offsets):
        assert (layer[:49, :49] == expected(offset)).all()


def test_geometries_share_the_frame(segment):
    patch = extract_patch(segment.surface, Region(16, 16, 16, 16), margin_cells=1)
    moved = patch.with_geometry(xyz=patch.xyz + np.array([3.0, 0.0, 0.0], np.float32))
    source = FrameSource(segment.volume, {"original": segment.surface, "moved": moved})
    frame = source.load(source.plan(View(WHOLE, 1.0, 0)))
    assert (frame.values["original"][0][:49, :49] == expected(0.0)).all()
    assert (frame.values["moved"][0][16:32, 16:32] == expected(3.0)).all()
    assert (frame.source["moved"][:8, :] == LEVEL_NONE).all() and not frame.values["moved"][0][:8, :].any()


# -- the loop ---------------------------------------------------------------------------


def test_loop_delivers_a_first_frame_and_then_the_loaded_one(segment):
    collector = Collector()
    loop = FrameLoop(make_source(segment), collector)
    try:
        serial = loop.show(View(WHOLE, 1.0, 0, OFFSETS))
        final = collector.wait_for(serial)
        assert final.complete and final.loaded == 1.0 and not final.error
        for layer, offset in zip(final.values["original"], OFFSETS):
            assert (layer[:49, :49] == expected(offset)).all()
        first = collector.frames[0]
        assert first.serial == serial and first.loading and not first.complete
        # Never blank: the first frame already has the coarse preview.
        assert (first.source["original"][:49, :49] != LEVEL_MISSING).all()
        # A cached view is final at once.
        count = len(collector.frames)
        again = loop.show(View(Region(0, 0, 32, 32), 1.0, 0, OFFSETS))
        assert collector.wait_for(again).complete
        assert len(collector.frames) == count + 1
        assert loop.show(View(Region(0, 0, 32, 32), 1.0, 0, OFFSETS)) == again  # same view: nothing new
    finally:
        loop.close()
    assert not any(thread.is_alive() for thread in loop._threads)


def test_the_latest_view_wins(segment):
    collector = Collector()
    loop = FrameLoop(make_source(segment), collector)
    try:
        serials = [loop.show(View(Region(0, 0, 20 + k, 20 + k), 1.0, 0)) for k in range(12)]
        final = collector.wait_for(serials[-1])
        assert final.plan.view.region.height == 31 and final.complete
        drawn = [frame.serial for frame in collector.frames]
        assert drawn == sorted(drawn) and len(set(drawn)) <= len(serials)
    finally:
        loop.close()


def test_loop_survives_a_view_it_cannot_draw(segment):
    collector = Collector()
    loop = FrameLoop(make_source(segment), collector)
    try:
        loop.show(View(WHOLE, 1.0, 7))  # no such level
        serial = loop.show(View(WHOLE, 2.0, 1))
        assert collector.wait_for(serial).complete
    finally:
        loop.close()
