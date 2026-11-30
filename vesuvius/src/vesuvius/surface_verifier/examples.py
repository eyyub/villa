"""Training examples: from a segment to an image, its masks and its labels.

:func:`make_example` runs the whole chain for one example:

1. :func:`draw_block` picks a place on a segment and takes the vertices around it.
2. :func:`~.sample.draw_sample` splits them into a current segment and an extension.
   Every grid cell the extension adds is one candidate.
3. For a corrupted example, a corruption moves all or part of the extension
   (:mod:`.corruptions`); the candidates it moves are labelled wrong.
4. Augmentations move every vertex, the same way for clean and corrupted examples.
5. The image is made, exactly as it would be for a tracer's output. There are
   two ways (``ExampleSettings.image``):

   * ``"cells"`` (the default): the image is drawn on the grid itself and every
     cell is the same block of pixels (:func:`~.flatten.grid_points`). The
     candidates then form a regular grid, which suits a convolutional network;
     the scale of the papyrus inside a cell follows the distance between its
     vertices.
   * ``"scale"``: one pixel is a fixed length of surface (:func:`~.flatten.cut_window`
     and :func:`~.flatten.pixel_points`). The papyrus is at one scale everywhere
     and a cell is as many pixels wide as its vertices are apart.

Whether an example is corrupted is drawn first. A draw that cannot be finished
(the corruption has no meaning there, or the window cannot be one flat image) is
drawn again with the same choice, so the share of corrupted examples is the one
asked for.

This module needs torch (the ``models`` extra).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np
import torch

from .corruptions import CannotApply, Displace, Hinge, OneOf, Shift, Sometimes, Stretch
from .flatten import cut_window, flatten, grid_points, left_out, pixel_points
from .geometry import MeshPatch
from .sample import Sample, draw_sample

Change = Callable[[Sample, torch.Generator], Sample]


class PointRenderer(Protocol):
    """What reads the CT at prepared points: :class:`~.render.Renderer` does."""

    def render_points(self, xyz: np.ndarray, normals: np.ndarray, *, step: float = 1.0) -> np.ndarray: ...


@dataclass(frozen=True)
class ExampleSettings:
    """How examples are made.

    ``image`` is how the image is drawn, see the module. For ``"cells"`` it shows
    ``cells`` (rows, cols) grid cells of ``per_cell`` pixels a side, so it is
    ``cells * per_cell`` pixels; for ``"scale"`` it is ``shape`` pixels at
    ``step`` voxels per pixel. The default ``per_cell`` is the distance between
    the vertices of the published segments, 20 voxels, so that a pixel is about
    a voxel there. ``check`` leaves out the places that cannot be
    laid flat or hold a jump (:func:`~.flatten.left_out`).
    ``corrupted_share`` is the share of examples with a corrupted extension,
    ``corruption`` what corrupts them, and ``augmentations`` what is then applied
    to every example in turn. By default a corruption takes between 30% and all
    of the extension, and its amount varies by half across it. ``extension`` is
    passed to :func:`~.sample.draw_extension`. ``fill`` is the image value of a
    pixel without a 3D point. ``attempts`` bounds the redraws of one example.
    """

    image: str = "cells"
    cells: tuple[int, int] = (12, 12)
    per_cell: int = 20
    shape: tuple[int, int] = (256, 256)
    step: float = 1.0
    check: bool = True
    corrupted_share: float = 0.5
    corruption: Change = OneOf((
        Hinge(share=(0.3, 1.0), vary=0.5), Shift(share=(0.3, 1.0), vary=0.5), Stretch(share=(0.3, 1.0), vary=0.5),
    ))
    augmentations: tuple[Change, ...] = (Sometimes(Displace(), 0.5),)
    extension: dict[str, Any] = field(default_factory=dict)
    fill: float = 0.0
    attempts: int = 50


@dataclass(frozen=True, eq=False)
class Example:
    """One example for the network.

    ``image`` is (layers, rows, cols) float32 CT values, ``fill`` where
    ``known`` (rows, cols) is False: there the surface has no point.
    ``candidate`` (rows, cols) marks the pixels that show a candidate, and
    ``wrong`` those of them that show a wrong one. ``cell`` (rows, cols) int64
    is the number of the grid cell each pixel lies in (-1 without a point), so
    the pixels of one candidate share a number: cell ``(r, c)`` of the sample's
    grid has the number ``r * (cols - 1) + c``. ``sample`` is what the example
    was made from, with its recipe and its labels per cell (``sample.wrong``).

    For an image drawn on the grid (``"cells"``), ``cell_known``,
    ``cell_candidate`` and ``cell_wrong`` are the same three masks with one
    element per cell shown, (cells rows, cells cols): element ``(a, b)`` is the
    block of pixels ``[a * per_cell : (a + 1) * per_cell, b * per_cell : (b + 1) * per_cell]``.
    A cell has all its pixels or none: a cell without four vertices, or beyond
    the grid, is a block of ``fill`` with ``known`` and ``cell_known`` False.
    """

    image: torch.Tensor
    known: torch.Tensor
    candidate: torch.Tensor
    wrong: torch.Tensor
    cell: torch.Tensor
    sample: Sample
    cell_known: torch.Tensor | None = None
    cell_candidate: torch.Tensor | None = None
    cell_wrong: torch.Tensor | None = None

    def labels(self) -> dict[int, bool]:
        """Every candidate the image shows, by its cell number: True when it is wrong."""
        shown = torch.unique(self.cell[self.candidate]).tolist()
        wrong = self.sample.wrong.flatten()
        return {number: bool(wrong[number]) for number in shown}


def block_half(settings: "ExampleSettings", spacing: float) -> int:
    """How many vertices to take each way around an image's centre: what the image shows, and room around it."""
    if settings.image == "cells":
        return max(settings.cells) // 2 + 4
    return int(math.ceil(0.75 * max(settings.shape) * float(settings.step) / float(spacing))) + 4


def block_at(patch: MeshPatch, middle: tuple[int, int], *, half: int) -> MeshPatch:
    """The square block of ``2 * half + 1`` vertices a side around the vertex ``middle`` (row, col) of ``patch``."""
    rows, cols = patch.shape
    row, col = int(middle[0]) - half, int(middle[1]) - half
    if row < 0 or col < 0 or row + 2 * half + 1 > rows or col + 2 * half + 1 > cols:
        raise ValueError(f"a block of {2 * half + 1} around {tuple(middle)} reaches past the surface grid {rows}x{cols}")
    if not patch.valid[row + half, col + half]:
        raise ValueError(f"the surface has no vertex at {tuple(middle)}")
    block = (slice(row, row + 2 * half + 1), slice(col, col + 2 * half + 1))
    return MeshPatch(
        xyz=patch.xyz[block], valid=patch.valid[block], scale=patch.scale,
        origin=(patch.origin[0] + row, patch.origin[1] + col), source=patch.source,
    )


def draw_block(patch: MeshPatch, generator: torch.Generator, *, half: int, filled: float = 0.5) -> MeshPatch:
    """A square block of ``2 * half + 1`` vertices a side around a random vertex of ``patch``.

    The middle vertex exists, and at least the share ``filled`` of the block does.
    Every vertex of the patch that can be a middle is equally likely.
    """
    rows, cols = patch.shape
    if rows < 2 * half + 1 or cols < 2 * half + 1:
        raise ValueError(f"the surface grid {rows}x{cols} is smaller than a block of {2 * half + 1}")
    middles = np.argwhere(patch.valid[half : rows - half, half : cols - half]) + half
    if not len(middles):
        raise ValueError("the surface has no vertex that can be the middle of a block")
    for _ in range(100):
        block = block_at(patch, middles[int(torch.randint(len(middles), (), generator=generator))], half=half)
        if block.valid.mean() >= filled:
            return block
    raise ValueError("no block of the surface is filled enough")


def _on_the_grid(sample: Sample, settings: ExampleSettings):
    """Pixel points of an image drawn on the grid, the patch origin they count from, and the first cell shown."""
    patch = sample.patch()
    corner = (patch.shape[0] // 2 - settings.cells[0] // 2, patch.shape[1] // 2 - settings.cells[1] // 2)
    if settings.check:
        r0, c0 = max(corner[0] - 1, 0), max(corner[1] - 1, 0)
        r1, c1 = corner[0] + settings.cells[0] + 2, corner[1] + settings.cells[1] + 2
        xyz, valid = patch.xyz[r0:r1, c0:c1], patch.valid[r0:r1, c0:c1]
        if left_out(xyz, valid, flatten(xyz, valid)) is not None:
            return None
    points = grid_points(patch, corner, cells=settings.cells, per_cell=settings.per_cell)
    return points, patch.origin, corner, 1.0 / (patch.scale[0] * settings.per_cell)


def _to_scale(sample: Sample, settings: ExampleSettings):
    """Pixel points of an image at one scale, and the patch origin they count from."""
    middle = (sample.xyz.shape[0] // 2, sample.xyz.shape[1] // 2)
    try:
        window = cut_window(sample.patch(), middle, shape=settings.shape, step=settings.step)
    except ValueError:
        return None
    if settings.check and left_out(window.patch.xyz, window.patch.valid, window.layout) is not None:
        return None
    points = pixel_points(window.patch, window.layout, origin=window.origin, shape=settings.shape, step=settings.step)
    return points, window.patch.origin, None, settings.step


def example_of(sample: Sample, renderer: PointRenderer, settings: ExampleSettings) -> Example | None:
    """The image and masks of ``sample``, or None when its place is left out or the image shows no candidate.

    This part is the same for a training sample and for a tracer's output.
    """
    if settings.image not in ("cells", "scale"):
        raise ValueError(f"image must be 'cells' or 'scale', got {settings.image!r}")
    drawn = (_on_the_grid if settings.image == "cells" else _to_scale)(sample, settings)
    if drawn is None:
        return None
    points, origin, corner, step = drawn
    cell = sample.pixel_cells(points, origin)
    inside = np.clip(cell, 0, None)
    candidates, labels = sample.candidates().cpu(), sample.wrong.cpu()
    candidate = points.valid & candidates.numpy().reshape(-1)[inside]
    if not candidate.any():
        return None
    wrong = candidate & labels.numpy().reshape(-1)[inside]
    image = renderer.render_points(points.xyz, points.normals, step=step)
    image = np.where(points.valid[None], np.nan_to_num(image, nan=settings.fill), settings.fill).astype(np.float32)
    per_cell = {}
    if corner is not None:
        rows, cols = candidates.shape
        shown = torch.zeros(2, *settings.cells, dtype=torch.bool)
        r0, c0 = max(corner[0], 0), max(corner[1], 0)
        r1, c1 = min(corner[0] + settings.cells[0], rows), min(corner[1] + settings.cells[1], cols)
        shown[:, r0 - corner[0] : r1 - corner[0], c0 - corner[1] : c1 - corner[1]] = torch.stack(
            [candidates[r0:r1, c0:c1], labels[r0:r1, c0:c1]]
        )
        blocks = points.valid.reshape(settings.cells[0], settings.per_cell, settings.cells[1], settings.per_cell)
        per_cell = {
            "cell_known": torch.from_numpy(blocks.all(axis=(1, 3))), "cell_candidate": shown[0], "cell_wrong": shown[1],
        }
    return Example(
        image=torch.from_numpy(image),
        known=torch.from_numpy(points.valid.copy()),
        candidate=torch.from_numpy(candidate),
        wrong=torch.from_numpy(wrong),
        cell=torch.from_numpy(cell),
        sample=sample,
        **per_cell,
    )


def segment_weights(patches: Sequence[MeshPatch]) -> torch.Tensor:
    """How likely each segment is to be drawn for an example: its number of vertices."""
    return torch.tensor([float(patch.valid.sum()) for patch in patches], dtype=torch.float64)


PLACE_ATTEMPTS = 4  # with ``blocks``, attempts on one block before the next one is asked for


def make_example(
    patches: Sequence[MeshPatch],
    renderers: Sequence[PointRenderer],
    generator: torch.Generator,
    settings: ExampleSettings = ExampleSettings(),
    *,
    weights: torch.Tensor | None = None,
    blocks: Callable[[int], tuple[int, MeshPatch]] | None = None,
) -> Example:
    """One training example from the segments ``patches`` (whole grids), read with their ``renderers``.

    A segment is drawn in proportion to its number of vertices, so every part of
    the surfaces is equally likely. ``weights`` is :func:`segment_weights` of
    ``patches``, for a caller that makes many examples and counts them once.

    With ``blocks``, the block is not drawn here: ``blocks(0)`` gives the
    number of a segment and a block of it (see :func:`draw_block`), and only
    the rest (the extension, the corruption, the augmentations) is drawn from
    ``generator``. Calls with the same ``blocks`` and different ``generator``
    give different examples of one block, which read the same part of the CT.
    A block is tried :data:`PLACE_ATTEMPTS` times; then ``blocks(1)`` is, and
    so on. ``patches`` is not read then.
    """
    if len(patches) != len(renderers) or not patches:
        raise ValueError("one renderer per segment is needed")
    if weights is None and blocks is None:
        weights = segment_weights(patches)
    corrupted = float(torch.rand((), generator=generator)) < settings.corrupted_share
    for attempt in range(settings.attempts):
        try:
            if blocks is not None:
                which, block = blocks(attempt // PLACE_ATTEMPTS)
            else:
                which = int(torch.multinomial(weights, 1, generator=generator))
                patch = patches[which]
                block = draw_block(patch, generator, half=block_half(settings, 1.0 / patch.scale[0]))
            sample = draw_sample(block, generator, **settings.extension)
            if corrupted:
                sample = settings.corruption(sample, generator)
            for change in settings.augmentations:
                sample = change(sample, generator)
        except (CannotApply, ValueError):
            continue
        if bool(sample.wrong.any()) != corrupted:
            raise ValueError("the corruption set no label: it cannot be used to make wrong candidates")
        example = example_of(sample, renderers[which], settings)
        if example is not None and bool(example.wrong.any()) == corrupted:
            return example
    raise RuntimeError(f"no example could be made in {settings.attempts} attempts")
