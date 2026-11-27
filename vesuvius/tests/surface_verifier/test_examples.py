"""Whole examples and the displacement augmentation, on a rolled sheet with a stand-in for the CT."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vesuvius.surface_verifier.corruptions import Displace, Hinge, Shift, Sometimes, Stretch  # noqa: E402
from vesuvius.surface_verifier.examples import (  # noqa: E402
    ExampleSettings, block_at, block_half, draw_block, example_of, make_example,
)
from vesuvius.surface_verifier.geometry import MeshPatch  # noqa: E402
from vesuvius.surface_verifier.sample import Sample, draw_sample, extension_masks  # noqa: E402

SPACING = 20.0
RADIUS = 900.0


def seeded(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def rolled_sheet(rows: int = 70, cols: int = 80) -> MeshPatch:
    row, col = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    turn = col * SPACING / RADIUS
    xyz = np.stack([2000 + RADIUS * np.cos(turn), 500 + row * SPACING, 2000 + RADIUS * np.sin(turn)], axis=-1)
    return MeshPatch(xyz=xyz, valid=np.ones((rows, cols), bool), scale=(1 / SPACING, 1 / SPACING), source="rolled")


class RadiusAsCT:
    """A stand-in for the CT: the value at a point is its distance from the roll's axis, per layer offset."""

    offsets = (-2.0, 0.0, 2.0)

    def render_points(self, xyz, normals, *, step=1.0):
        layers = [xyz + offset * normals for offset in self.offsets]
        return np.stack([np.hypot(p[..., 0] - 2000, p[..., 2] - 2000) for p in layers]).astype(np.float32)


# Two ways of drawing the image, both 96 x 96 pixels: every grid cell 16 x 16 pixels, or one pixel per voxel.
CELLS = ExampleSettings(cells=(6, 6), per_cell=16)
SCALE = ExampleSettings(image="scale", shape=(96, 96))
BOTH = pytest.mark.parametrize("settings", [CELLS, SCALE], ids=["cells", "scale"])


def test_displacing_moves_every_vertex_a_little_and_smoothly():
    sample = draw_sample(rolled_sheet(30, 30), seeded(1))
    out = Displace(size=(0.8, 0.8), smooth=4)(sample, seeded(2))
    move = out.xyz - sample.xyz
    assert float(move.norm(dim=-1).max()) == pytest.approx(0.8, abs=2e-3)
    assert (move.norm(dim=-1) > 0).float().mean() > 0.99
    between_neighbours = (move[:, 1:] - move[:, :-1]).norm(dim=-1).max()
    assert between_neighbours < 0.6  # neighbours move together (independent moves would differ by up to 1.6)
    assert torch.equal(out.wrong, sample.wrong) and out.recipe[-1][0] == "Displace"
    for mask in ("valid", "current", "extension"):
        assert torch.equal(getattr(out, mask), getattr(sample, mask))
    assert torch.equal(Displace()(sample, seeded(5)).xyz, Displace()(sample, seeded(5)).xyz)

    # Applied only sometimes: with the probability given.
    applied = sum(Sometimes(Displace(), 0.25)(sample, seeded(seed)) is not sample for seed in range(400))
    assert 70 < applied < 130


def test_a_block_is_centred_on_an_existing_vertex():
    sheet = rolled_sheet()
    valid = np.array(sheet.valid)
    valid[:, :30] = False
    holed = sheet.with_geometry(valid=valid)
    assert block_half(CELLS, SPACING) == 7  # 6 cells shown, and 4 vertices around them
    half = block_half(SCALE, SPACING)
    assert half == 8
    for seed in range(20):
        block = draw_block(holed, seeded(seed), half=half)
        assert block.shape == (17, 17) and block.valid[half, half] and block.valid.mean() >= 0.5
        row, col = block.origin
        assert np.array_equal(block.xyz, holed.xyz[row : row + 17, col : col + 17])
    with pytest.raises(ValueError, match="smaller than a block"):
        draw_block(sheet, seeded(), half=40)

    # A block at a chosen vertex.
    block = block_at(sheet, (30, 40), half=5)
    assert block.origin == (25, 35) and np.array_equal(block.xyz, sheet.xyz[25:36, 35:46])
    with pytest.raises(ValueError, match="reaches past the surface grid"):
        block_at(sheet, (3, 40), half=5)
    with pytest.raises(ValueError, match="has no vertex at"):
        block_at(holed, (30, 10), half=5)


@BOTH
def test_an_example_has_its_image_masks_and_label(settings):
    sheet, ct = rolled_sheet(), RadiusAsCT()
    wrong = mixed = empty = 0
    for seed in range(40):
        example = make_example([sheet], [ct], seeded(seed), settings)
        again = make_example([sheet], [ct], seeded(seed), settings)
        assert torch.equal(example.image, again.image) and example.sample.recipe == again.sample.recipe
        assert example.image.shape == (3, 96, 96) and example.image.dtype == torch.float32
        assert example.known.shape == example.candidate.shape == (96, 96)
        assert example.candidate.any() and not (example.candidate & ~example.known).any()
        assert (example.image[:, ~example.known] == 0).all()  # the fill value
        assert example.known[46:50, 46:50].any()  # the image is centred on the border of the current segment
        steps = [name for name, _ in example.sample.recipe]
        assert steps[0] == "extension"
        corrupted = any(name in ("Hinge", "Shift", "Stretch") for name in steps)
        assert bool(example.wrong.any()) == bool(example.sample.wrong.any()) == corrupted
        assert not (example.wrong & ~example.candidate).any()
        wrong += corrupted

        # One number per grid cell: the pixels of a candidate share it, and each candidate has one label.
        labels = example.labels()
        assert labels and any(labels.values()) == corrupted
        for number, label in labels.items():
            pixels = example.cell == number
            assert example.candidate[pixels].all() and (example.wrong[pixels] == label).all()
        if settings is CELLS:
            # Every cell shown is one block of 16 x 16 pixels, so the masks are also given per cell.
            assert example.cell_candidate.shape == example.cell_wrong.shape == (6, 6)
            spread = lambda mask: mask.repeat_interleave(16, 0).repeat_interleave(16, 1)
            assert torch.equal(spread(example.cell_candidate), example.candidate)
            assert torch.equal(spread(example.cell_known), example.known)  # a cell has all its pixels or none
            empty += int((~example.cell_known).sum())
            assert torch.equal(spread(example.cell_wrong), example.wrong)
            assert int(example.cell_candidate.sum()) == len(labels)
            blocks = example.cell.reshape(6, 16, 6, 16)
            assert (blocks == blocks[:, :1, :, :1]).all()
        else:
            assert example.cell_known is None and example.cell_candidate is None and example.cell_wrong is None
        if corrupted and "share" in dict(example.sample.recipe[1][1]):
            mixed += len(set(labels.values())) == 2

        # The stand-in CT is the distance from the axis: a right candidate reads the sheet's radius
        # (within the displacement and the pull of moved neighbours), a hinged or shifted one does not.
        middle = example.image[1]
        right = example.candidate & ~example.wrong
        if right.any():
            assert float((middle[right] - RADIUS).abs().max()) < 2.0
        if corrupted and steps[1] in ("Hinge", "Shift"):
            assert float((middle[example.wrong] - RADIUS).abs().max()) > 2.5
    assert 12 <= wrong <= 28 and mixed >= 3  # some examples hold right and wrong candidates together
    assert settings is SCALE or empty > 100  # cells beyond the extension are blocks of the fill value, marked not known


@BOTH
def test_the_share_of_wrong_examples_is_the_one_asked_for_even_when_a_corruption_often_fails(settings):
    sheet, ct = rolled_sheet(24, 24), RadiusAsCT()  # blocks reach the grid's edge: making longer often fails
    settings = replace(settings, corruption=Stretch(amount=(0.3, 0.3)), augmentations=())
    labels = [bool(make_example([sheet], [ct], seeded(seed), settings).wrong.any()) for seed in range(60)]
    drawn = [float(torch.rand((), generator=seeded(seed))) < 0.5 for seed in range(60)]
    assert labels == drawn

    with pytest.raises(ValueError, match="set no label"):
        make_example([sheet], [ct], seeded(1), replace(settings, corrupted_share=1.0, corruption=Stretch(wrong=False)))


@BOTH
def test_a_tracer_sample_is_turned_into_an_example_the_same_way(settings):
    sheet, ct = rolled_sheet(17, 17), RadiusAsCT()
    sample = draw_sample(sheet, seeded(3))
    example = example_of(sample, ct, settings)
    assert example is not None and not example.wrong.any() and example.sample is sample
    hinged = example_of(Hinge()(sample, seeded(3)), ct, settings)
    assert torch.equal(hinged.wrong, hinged.candidate) and hinged.candidate.any()
    with pytest.raises(ValueError, match="image must be"):
        example_of(sample, ct, replace(settings, image="other"))


def test_only_an_image_drawn_on_the_grid_keeps_the_pixels_of_a_candidate_when_its_vertices_move():
    sheet, ct = rolled_sheet(17, 17), RadiusAsCT()
    current, extension = extension_masks(torch.tensor(sheet.valid), seeded(), side="right", width=2)
    sample = Sample.from_patch(sheet, current, extension)
    longer = Stretch(amount=(0.3, 0.3))
    for seed in range(20):  # the sign is drawn: take a draw that makes the extension longer
        stretched = longer(sample, seeded(seed))
        if stretched.recipe[-1][1]["amount"] > 0:
            break
    moved = {"stretched": stretched, "shifted": Shift()(sample, seeded(1)), "hinged": Hinge()(sample, seeded(1))}

    clean = example_of(sample, ct, CELLS)
    assert int(clean.candidate.sum()) == 2 * 6 * 16 * 16  # two columns of six cells, 256 pixels each
    for name, other in moved.items():
        assert torch.equal(example_of(other, ct, CELLS).candidate, clean.candidate), name

    # At one pixel per voxel, a cell is as wide as its vertices are apart: the stretched extension covers more pixels.
    to_scale = int(example_of(sample, ct, SCALE).candidate.sum())
    assert int(example_of(stretched, ct, SCALE).candidate.sum()) > 1.1 * to_scale
