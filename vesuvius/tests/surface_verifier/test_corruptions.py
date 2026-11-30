"""Samples, extensions, candidates and corruptions, on sheets whose shape is known exactly."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vesuvius.surface_verifier.corruptions import (  # noqa: E402
    CannotApply, Hinge, OneOf, Shift, Stretch, corrupt_at, surface_at,
)
from vesuvius.surface_verifier.flatten import cut_window, left_out, pixel_points  # noqa: E402
from vesuvius.surface_verifier.geometry import MeshPatch  # noqa: E402
from vesuvius.surface_verifier.sample import SIDES, Sample, candidate_cells, extension_masks, draw_extension, draw_sample  # noqa: E402

SPACING = 20.0
RADIUS = 900.0


def seeded(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def flat_sheet(rows: int = 12, cols: int = 12) -> MeshPatch:
    """A flat sheet in the plane z = 0: x grows with the column, y with the row."""
    row, col = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    xyz = np.stack([col * SPACING, row * SPACING, np.zeros_like(row)], axis=-1)
    return MeshPatch(xyz=xyz, valid=np.ones((rows, cols), bool), scale=(1 / SPACING, 1 / SPACING))


def rolled_sheet(rows: int = 14, cols: int = 14) -> MeshPatch:
    """A sheet rolled around the y axis at RADIUS: columns go around, rows go along the axis."""
    row, col = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    turn = col * SPACING / RADIUS
    xyz = np.stack([2000 + RADIUS * np.cos(turn), 500 + row * SPACING, 2000 + RADIUS * np.sin(turn)], axis=-1)
    return MeshPatch(xyz=xyz, valid=np.ones((rows, cols), bool), scale=(1 / SPACING, 1 / SPACING))


def radius_of(xyz: torch.Tensor) -> torch.Tensor:
    return torch.hypot(xyz[..., 0] - 2000, xyz[..., 2] - 2000)


def strip_sample(patch: MeshPatch, *, width: int = 3, side: str = "right") -> Sample:
    current, extension = extension_masks(torch.tensor(patch.valid), seeded(), side=side, width=width)
    return Sample.from_patch(patch, current, extension)


def test_a_strip_is_whole_columns_or_rows_on_the_chosen_side():
    valid = torch.ones(10, 12, dtype=torch.bool)
    row, col = torch.meshgrid(torch.arange(10), torch.arange(12), indexing="ij")
    expected = {
        "right": (col < 7, (col >= 7) & (col < 9)),
        "left": (col > 4, (col <= 4) & (col > 2)),
        "down": (row < 6, (row >= 6) & (row < 8)),
        "up": (row > 3, (row <= 3) & (row > 1)),
    }
    for side in SIDES:
        current, extension = extension_masks(valid, seeded(), side=side, width=2)
        assert torch.equal(current, expected[side][0]), side
        assert torch.equal(extension, expected[side][1]), side
        assert current[5, 6]  # the middle vertex belongs to the current segment

    # The extension starts where it is told to, and vertices that do not exist are in neither mask.
    valid[3, 4] = valid[3, 9] = False
    current, extension = extension_masks(valid, seeded(), side="right", start=9, width=1)
    assert torch.equal(extension, (col == 9) & valid)
    assert torch.equal(current, (col < 9) & valid)


def test_a_ragged_border_steps_by_at_most_its_setting_and_reaches_corners():
    valid = torch.ones(30, 30, dtype=torch.bool)
    current, extension = extension_masks(valid, seeded(3), side="right", ragged=1)
    border = current.sum(dim=1)  # the first column outside the current segment, per row
    steps = (border[1:] - border[:-1]).abs()
    assert steps.max() == 1 and border[15] == 16

    # Width 1 means: every extension vertex touches the current segment, by a side or by a corner.
    touching = torch.nn.functional.max_pool2d(current[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0
    assert torch.equal(extension, touching & ~current)
    by_a_side = torch.zeros_like(current)
    by_a_side[:, 1:] |= current[:, :-1]
    by_a_side[1:] |= current[:-1]
    by_a_side[:-1] |= current[1:]
    assert (extension & ~by_a_side).any()  # some touch only at a corner


def test_a_square_candidate_is_one_cell_that_touches_the_current_segment():
    valid = torch.ones(20, 20, dtype=torch.bool)

    # Beyond a straight border, one cell needs two new vertices.
    current, extension = extension_masks(valid, seeded(), side="right", square=True)
    cells = candidate_cells(current | extension, extension)
    assert cells.sum() == 1 and extension.sum() == 2
    row, col = (int(v) for v in cells.nonzero()[0])
    assert col == 10 and abs(row - 10) <= 1
    assert current[row, col] and current[row + 1, col] and extension[row, col + 1] and extension[row + 1, col + 1]

    # In the notches of a ragged border, a cell can also need one new vertex, or three.
    # In a notch the vertices of one cell complete its neighbouring cells as well: up to four.
    sizes, counts = set(), set()
    for seed in range(60):
        current, extension = extension_masks(valid, seeded(seed), side="down", ragged=1, square=True)
        cells = candidate_cells(current | extension, extension)
        for row, col in cells.nonzero().tolist():
            assert (current | extension)[row : row + 2, col : col + 2].all()
        rows, cols = extension.nonzero().unbind(dim=1)
        assert rows.max() - rows.min() <= 1 and cols.max() - cols.min() <= 1  # the corners of one cell
        sizes.add(int(extension.sum()))
        counts.add(int(cells.sum()))
    assert sizes == {1, 2, 3} and min(counts) == 1 and max(counts) <= 4


def test_every_candidate_vertex_completes_a_cell():
    valid = torch.ones(24, 24, dtype=torch.bool)
    valid[10:13, 13:16] = False  # a hole where the extension would be
    for seed in range(40):
        current, extension, _ = draw_extension(valid, seeded(seed))
        cells = candidate_cells(current | extension, extension)
        corner = torch.zeros_like(extension)
        corner[:-1, :-1] |= cells
        corner[:-1, 1:] |= cells
        corner[1:, :-1] |= cells
        corner[1:, 1:] |= cells
        assert cells.any() and not (extension & ~corner).any()


def test_an_extension_drawn_anywhere_has_the_current_segment_on_both_sides():
    valid = torch.ones(21, 21, dtype=torch.bool)
    starts, both_sides, applied = set(), 0, {"Hinge": 0, "Shift": 0, "Stretch": 0}
    for seed in range(60):
        current, extension, (_, values) = draw_extension(valid, seeded(seed), anywhere=True)
        plain = draw_extension(valid, seeded(seed))
        # The shape, the side and the width are those drawn without it; only the place differs, and nothing is left out.
        assert {key: values[key] for key in ("shape", "side", "width", "ragged")} == {key: plain[2][1][key] for key in ("shape", "side", "width", "ragged")}
        assert values["anywhere"] is True and "anywhere" not in plain[2][1] and plain[2][1]["start"] is None
        assert torch.equal(current | extension, valid) and not (current & extension).any()
        assert 4 <= values["start"] <= 17 - values["width"]
        starts.add(values["start"])
        along = extension.nonzero()[:, 1 if values["side"] in ("right", "left") else 0]
        of_current = current.nonzero()[:, 1 if values["side"] in ("right", "left") else 0]
        both_sides += bool((of_current < along.min()).any() and (of_current > along.max()).any())
        # A corruption moves extension vertices only (one that cannot be applied to a sample says so, as without ``anywhere``).
        sample = Sample.from_patch(rolled_sheet(21, 21), current, extension)
        for change in (Hinge(), Shift(), Stretch()):
            try:
                moved = change(sample, seeded(seed))
            except CannotApply:
                continue
            differs = (moved.xyz - sample.xyz).norm(dim=-1) > 1e-4
            assert differs.any() and not (differs & ~extension).any()
            applied[type(change).__name__] += 1
    assert both_sides == 60 and len(starts) >= 8
    assert applied["Shift"] == 60 and applied["Hinge"] >= 50 and applied["Stretch"] >= 40


def test_drawing_a_candidate_is_repeatable_and_covers_every_shape_and_side():
    valid = torch.ones(24, 24, dtype=torch.bool)
    valid[:2] = False
    seen = set()
    for seed in range(60):
        current, extension, (name, values) = draw_extension(valid, seeded(seed))
        again = draw_extension(valid, seeded(seed))
        assert torch.equal(current, again[0]) and torch.equal(extension, again[1]) and values == again[2][1]
        assert name == "extension"
        assert not (current & extension).any() and not ((current | extension) & ~valid).any()
        seen.add((values["shape"], values["side"]))
    assert len(seen) == 12

    with pytest.raises(ValueError, match="no current segment or no extension"):
        extension_masks(torch.zeros(8, 8, dtype=torch.bool), seeded())


def test_a_sample_shows_only_the_current_segment_and_the_candidate():
    sheet = flat_sheet()
    sample = strip_sample(sheet, width=2)
    patch = sample.patch()
    assert patch.valid[:, :9].all() and not patch.valid[:, 9:].any()
    assert not sample.wrong.any() and sample.recipe == ()
    with pytest.raises(ValueError, match="both current segment and extension"):
        Sample.from_patch(sheet, sample.current, sample.current)


def test_a_hinge_turns_the_candidate_about_the_border_by_the_drawn_angle():
    sample = strip_sample(flat_sheet(), width=3)
    out = Hinge(angle=(10.0, 10.0), least=0.0)(sample, seeded())
    (name, values), = out.recipe
    assert name == "Hinge" and abs(values["angle"]) == pytest.approx(10.0)
    assert out.wrong.any() and torch.equal(out.wrong, out.candidates()) and not sample.wrong.any()

    # Columns 7, 8, 9 are 20, 40, 60 voxels from the last column of the current segment (column 6).
    side = math.copysign(1.0, values["angle"])
    for col, reach in ((7, 20.0), (8, 40.0), (9, 60.0)):
        off_sheet = out.xyz[:, col, 2]
        assert torch.allclose(off_sheet, torch.full_like(off_sheet, side * reach * math.sin(math.radians(10.0))), atol=1e-3)
        assert torch.allclose((out.xyz[:, col] - out.xyz[:, 6]).norm(dim=-1), torch.full((12,), reach), atol=1e-3)
    assert float(out.xyz[0, 7, 2].abs()) == pytest.approx(3.473, abs=1e-3)

    # Nothing else moves, and no mask changes.
    assert torch.equal(out.xyz[~sample.extension], sample.xyz[~sample.extension])
    for mask in ("valid", "current", "extension"):
        assert torch.equal(getattr(out, mask), getattr(sample, mask))


def test_a_hinge_moves_the_far_end_at_least_its_smallest_size():
    sheet = flat_sheet()
    current, extension = extension_masks(torch.tensor(sheet.valid), seeded(), side="up", square=True)
    sample = Sample.from_patch(sheet, current, extension)
    out = Hinge(angle=(1.0, 1.0), least=4.0)(sample, seeded())
    moved = (out.xyz - sample.xyz)[sample.extension]
    assert moved.shape == (2, 3)
    assert torch.allclose(moved[:, 2].abs(), torch.full((2,), 4.0), atol=1e-3)  # 20 voxels at 1 degree would be 0.35


def test_a_shift_puts_the_candidate_beside_the_sheet():
    sample = strip_sample(rolled_sheet(), width=3, side="left")
    out = Shift(distance=(6.0, 6.0))(sample, seeded(1))
    change = radius_of(out.xyz) - radius_of(sample.xyz)
    assert change[sample.extension].abs().sub(6.0).abs().max() < 0.05
    assert change[sample.extension].sign().unique().numel() == 1
    assert torch.equal(out.xyz[..., 1], sample.xyz[..., 1])  # no move along the roll's axis
    assert torch.equal(out.xyz[~sample.extension], sample.xyz[~sample.extension])
    assert torch.equal(out.wrong, out.candidates()) and out.recipe[0][0] == "Shift"


def test_a_stretch_slides_the_candidate_along_the_sheet():
    sample = strip_sample(rolled_sheet(), width=3)
    for seed in range(6):  # both longer and shorter
        out = Stretch(amount=(0.25, 0.25))(sample, seeded(seed))
        amount = out.recipe[0][1]["amount"]
        assert abs(amount) == pytest.approx(0.25)
        assert (radius_of(out.xyz) - RADIUS).abs().max() < 0.05  # still on the sheet
        turn = torch.atan2(out.xyz[..., 2] - 2000, out.xyz[..., 0] - 2000) * RADIUS / SPACING  # in columns
        for col in (8, 9, 10):  # the current segment ends at column 7
            assert torch.allclose(turn[:, col], torch.full((14,), 7 + (1 + amount) * (col - 7)), atol=0.01)
        assert torch.equal(out.xyz[~sample.extension], sample.xyz[~sample.extension])

    # Used as augmentation, it leaves the label alone.
    assert not Stretch(wrong=False)(sample, seeded()).wrong.any()

    # A extension at the edge of the grid cannot be made longer: there is no surface to slide onto.
    sheet = rolled_sheet()
    current, extension = extension_masks(torch.tensor(sheet.valid), seeded(), start=11, width=3)
    at_the_edge = Sample.from_patch(sheet, current, extension)
    outcomes = set()
    for seed in range(8):
        try:
            Stretch(amount=(0.25, 0.25))(at_the_edge, seeded(seed))
            outcomes.add("applied")
        except CannotApply:
            outcomes.add("cannot")
    assert outcomes == {"applied", "cannot"}


def test_one_of_draws_each_choice_and_is_repeatable():
    sample = strip_sample(rolled_sheet(), width=2)
    corruption = OneOf((Hinge(), Shift(), Stretch(amount=(0.1, 0.2))))
    names = set()
    for seed in range(30):
        out = corruption(sample, seeded(seed))
        again = corruption(sample, seeded(seed))
        assert torch.equal(out.xyz, again.xyz) and out.recipe == again.recipe
        names.add(out.recipe[-1][0])
    assert names == {"Hinge", "Shift", "Stretch"}
    assert OneOf((Hinge(), Shift()), weights=(0.0, 1.0))(sample, seeded()).recipe[-1][0] == "Shift"


def test_a_candidate_next_to_missing_vertices_still_gets_its_normals():
    sheet = rolled_sheet()
    valid = np.array(sheet.valid)
    valid[3, 8] = valid[5, 9] = valid[9, 11] = False  # holes in the extension and just past it
    holed = sheet.with_geometry(valid=valid)
    sample = strip_sample(holed, width=3)
    for corruption in (Hinge(angle=(12.0, 12.0)), Shift(distance=(5.0, 5.0))):
        out = corruption(sample, seeded())
        assert torch.isfinite(out.xyz[sample.shown]).all()
        change = (radius_of(out.xyz) - radius_of(sample.xyz))[sample.extension].abs()
        assert change.max() > 3.0


def test_a_sample_goes_through_window_cutting_clean_or_corrupted():
    sheet = rolled_sheet(40, 40)
    for seed in range(6):
        sample = draw_sample(sheet, seeded(seed))
        assert sample.recipe[0][0] == "extension"
        for made in (sample, Hinge()(sample, seeded(2)), Shift()(sample, seeded(2))):
            window = cut_window(made.patch(), (20.0, 20.0), shape=(128, 128))
            assert left_out(window.patch.xyz, window.patch.valid, window.layout) is None
            points = pixel_points(window.patch, window.layout, origin=window.origin, shape=(128, 128))
            assert points.valid[60:68, 60:68].any()


def test_candidate_pixels_are_those_of_the_cells_the_candidate_completes():
    sheet = flat_sheet(41, 41)
    shape = (128, 128)

    def image_of(sample):
        window = cut_window(sample.patch(), (20.0, 20.0), shape=shape)
        points = pixel_points(window.patch, window.layout, origin=window.origin, shape=shape)
        cell = sample.pixel_cells(points, window.patch.origin)
        return points, points.valid & sample.candidates().numpy().reshape(-1)[np.clip(cell, 0, None)]

    # A strip of columns 21 and 22 beyond a current segment that ends at column 20, the image's middle:
    # the two cells between columns 20 and 22 are 40 voxels wide, so 40 pixel columns show the extension.
    points, shown = image_of(strip_sample(sheet, width=2))
    assert shown[:, 66:102].all() and not shown[:, :62].any()
    assert not points.valid[:, 106:].any() and points.valid[:, :62].all()
    assert abs(int(shown.sum()) - 40 * 128) <= 2 * 128
    hinged = Hinge()(strip_sample(sheet, width=2), seeded())
    assert abs(int(image_of(hinged)[1].sum()) - 40 * 128) <= 3 * 128  # a corruption keeps the mask

    # One cell beyond the border: 20 x 20 voxels.
    current, extension = extension_masks(torch.tensor(sheet.valid), seeded(), square=True)
    sample = Sample.from_patch(sheet, current, extension)
    assert sample.candidates().sum() == 1
    assert abs(int(image_of(sample)[1].sum()) - 400) <= 60

    # One vertex sticking out of a straight border completes no cell: no pixel shows it.
    lone = torch.zeros_like(extension)
    lone[20, 21] = True
    sample = Sample.from_patch(sheet, current, lone)
    points, shown = image_of(sample)
    assert not sample.candidates().any() and not shown.any() and points.valid[:, :62].all()


def test_each_cell_of_an_extension_is_a_candidate_with_its_own_label():
    sample = strip_sample(rolled_sheet(), width=3)
    assert sample.candidates().sum() == 13 * 3 and not sample.wrong.any()

    # A corruption of part of the extension: the candidates with a moved corner are wrong, the others stay right.
    out = Shift(distance=(6.0, 6.0), share=(0.4, 0.4))(sample, seeded(4))
    moved = (out.xyz - sample.xyz).norm(dim=-1) > 0
    assert int(moved.sum()) == round(0.4 * int(sample.extension.sum())) and not (moved & ~sample.extension).any()
    assert out.recipe[-1][1]["share"] == pytest.approx(0.4, abs=0.02)
    assert out.wrong.any() and (out.candidates() & ~out.wrong).any() and not (out.wrong & ~out.candidates()).any()

    # Wrong is every candidate whose surface changed, right every candidate whose surface did not:
    # also a cell whose own corners stayed put is bent when a vertex next to a corner moved.
    middles = out.candidates().nonzero().float() + 0.5
    before = surface_at(sample.xyz, sample.valid, middles)[0]
    after = surface_at(out.xyz, out.valid, middles)[0]
    changed = (after - before).norm(dim=-1) > 1e-3
    assert torch.equal(changed, out.wrong[out.candidates()])
    own = moved[:-1, :-1] | moved[:-1, 1:] | moved[1:, :-1] | moved[1:, 1:]
    assert (out.wrong & ~own).any()
    rows, cols = moved.nonzero().unbind(dim=1)
    assert (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1) <= 2 * moved.sum()  # one compact part

    # Labels belong to candidates only.
    with pytest.raises(ValueError, match="only a candidate can be wrong"):
        Sample(xyz=sample.xyz, valid=sample.valid, current=sample.current, extension=sample.extension,
               wrong=torch.ones(13, 13, dtype=torch.bool))


def test_the_amount_of_a_corruption_can_vary_across_the_extension():
    sample = strip_sample(rolled_sheet(), width=3)
    out = Shift(distance=(6.0, 6.0), vary=0.5)(sample, seeded(2))
    change = (radius_of(out.xyz) - radius_of(sample.xyz)).abs()
    inside = change[sample.extension]
    assert float(inside.min()) == pytest.approx(6.0, abs=0.05)  # the drawn amount is the smallest
    assert float(inside.max()) == pytest.approx(9.0, abs=0.05)  # and 1 + vary times it the largest
    assert (change[:, 8:11][1:] - change[:, 8:11][:-1]).abs().max() < 1.0  # it changes smoothly
    assert out.recipe[-1][1]["vary"] == 0.5 and torch.equal(out.wrong, out.candidates())

    # A hinge whose angle varies still moves its farthest vertex at least the smallest size.
    hinged = Hinge(angle=(1.0, 1.0), least=4.0, vary=0.5)(sample, seeded(2))
    off = (radius_of(hinged.xyz) - radius_of(sample.xyz)).abs()[sample.extension]
    assert 3.9 < float(off.max()) < 4.3


def test_a_corruption_can_be_given_its_side_and_applied_to_chosen_candidates():
    sample = strip_sample(rolled_sheet(), width=3)
    # The side is fixed instead of drawn: the same amount whatever the seed.
    for seed in range(6):
        assert Shift(distance=(5.0, 5.0), direction=-1)(sample, seeded(seed)).recipe[-1][1]["distance"] == -5.0
        assert Hinge(angle=(12.0, 12.0), least=0.0, direction=1)(sample, seeded(seed)).recipe[-1][1]["angle"] == 12.0
        assert Stretch(amount=(0.2, 0.2), direction=-1)(sample, seeded(seed)).recipe[-1][1]["amount"] == pytest.approx(-0.2)

    # Chosen candidates: the extension vertices at their corners move, the others stay.
    cells = torch.zeros(13, 13, dtype=torch.bool)
    cells[5, 9] = True  # corners (5, 9), (5, 10), (6, 9), (6, 10); column 7 is the border, so all four are extension
    assert sample.candidates()[5, 9] and sample.extension[5:7, 9:11].all()
    out = corrupt_at(Shift(distance=(5.0, 5.0), direction=1), sample, seeded(), cells)
    moved = (out.xyz - sample.xyz).norm(dim=-1) > 0
    expected = torch.zeros(14, 14, dtype=torch.bool)
    expected[5:7, 9:11] = True
    assert torch.equal(moved, expected) and out.recipe == (("Shift", {"distance": 5.0}),)
    assert torch.equal(out.extension, sample.extension) and out.wrong[5, 9] and not out.wrong[0, 9]

    # A second corruption elsewhere keeps the first one's moves, labels and recipe.
    cells2 = torch.zeros(13, 13, dtype=torch.bool)
    cells2[11, 8] = True
    twice = corrupt_at(Hinge(angle=(20.0, 20.0), least=0.0, direction=-1), out, seeded(), cells2)
    assert torch.equal(twice.xyz[5:7, 9:11], out.xyz[5:7, 9:11]) and (twice.wrong & out.wrong).sum() == out.wrong.sum()
    assert [name for name, _ in twice.recipe] == ["Shift", "Hinge"] and twice.wrong[11, 8]

    # An augmentation applied this way sets no label; cells that are not candidates cannot be chosen.
    assert not corrupt_at(Stretch(amount=(0.1, 0.1), wrong=False), sample, seeded(), cells).wrong.any()
    with pytest.raises(CannotApply, match="none of the chosen cells is a candidate"):
        corrupt_at(Shift(), sample, seeded(), torch.zeros(13, 13, dtype=torch.bool))
