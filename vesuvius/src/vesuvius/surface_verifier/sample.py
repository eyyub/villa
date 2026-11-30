"""Samples: a block of a surface's vertex grid split into a current segment and an extension.

A tracer grows a surface by adding vertices to the ones it already has. A
:class:`Sample` is one such moment: the vertices the tracer has (the *current
segment*) and the vertices it proposes to add (the *extension*). Vertices that
are neither are not shown to the network: at inference nothing has been traced
there.

What is judged is surface, and a vertex alone has none: the surface is made of
grid cells with four existing corners. Each cell that exists only because of
the extension is one *candidate* (:func:`candidate_cells`), with its own label:
right when it lies on the sheet, wrong when it does not. An extension of many
cells is many candidates. Every extension vertex made here is a corner of at
least one candidate.

:func:`extension_masks` and :func:`draw_extension` make the two masks for
training. They never look at the labels, and a corruption (:mod:`.corruptions`)
never changes them, so the masks carry no information about the labels.

This module needs torch (the ``models`` extra).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .flatten import PixelPoints
from .geometry import MeshPatch

SIDES = ("right", "down", "left", "up")
SHAPES = ("square", "ragged", "strip")


def _cells_with(mask: torch.Tensor, *, every: bool) -> torch.Tensor:
    """The grid cells with every corner, or with any corner, in ``mask``: (rows - 1, cols - 1) bool."""
    a, b, c, d = mask[:-1, :-1], mask[:-1, 1:], mask[1:, :-1], mask[1:, 1:]
    return (a & b & c & d) if every else (a | b | c | d)


def candidate_cells(shown: torch.Tensor, extension: torch.Tensor) -> torch.Tensor:
    """The candidates of an extension: (rows - 1, cols - 1) bool over the grid cells.

    Cell ``(r, c)`` has the corners ``(r, c)``, ``(r, c + 1)``, ``(r + 1, c)`` and
    ``(r + 1, c + 1)``. It is a candidate when all four are shown and at least one
    is an extension vertex: it is surface only because of the extension.
    """
    return _cells_with(shown, every=True) & _cells_with(extension, every=False)


def corners_of(cells: torch.Tensor) -> torch.Tensor:
    """The vertices that are a corner of one of ``cells``: (rows, cols) bool."""
    corners = torch.zeros(cells.shape[0] + 1, cells.shape[1] + 1, dtype=torch.bool, device=cells.device)
    corners[:-1, :-1] |= cells
    corners[:-1, 1:] |= cells
    corners[1:, :-1] |= cells
    corners[1:, 1:] |= cells
    return corners


@dataclass(frozen=True, eq=False)
class Sample:
    """A block of vertices, which of them are the current segment and the extension, and the candidates' labels.

    ``xyz`` is (rows, cols, 3) float32 in level-0 volume voxels and ``valid``
    (rows, cols) says which vertices exist. ``current`` and ``extension`` are
    disjoint (rows, cols) masks inside ``valid``. ``wrong`` is (rows - 1, cols - 1)
    over the grid cells: True for the candidates that do not lie on the sheet
    (all False when left out). Only a corruption sets it. ``recipe`` lists what
    made the sample, each step as ``(name, values)``.
    """

    xyz: torch.Tensor
    valid: torch.Tensor
    current: torch.Tensor
    extension: torch.Tensor
    wrong: torch.Tensor | None = None
    recipe: tuple[tuple[str, dict[str, Any]], ...] = ()
    scale: tuple[float, float] = (1.0, 1.0)
    origin: tuple[int, int] = (0, 0)
    source: str = ""

    def __post_init__(self) -> None:
        shape = self.xyz.shape[:2]
        if self.xyz.ndim != 3 or self.xyz.shape[-1] != 3:
            raise ValueError(f"xyz must be (rows, cols, 3), got {tuple(self.xyz.shape)}")
        for name in ("valid", "current", "extension"):
            mask = getattr(self, name)
            if mask.dtype != torch.bool or mask.shape != shape:
                raise ValueError(f"{name} must be a bool mask of shape {tuple(shape)}")
        if (self.current & self.extension).any():
            raise ValueError("a vertex cannot be both current segment and extension")
        if ((self.current | self.extension) & ~self.valid).any():
            raise ValueError("the current segment and the extension must lie on existing vertices")
        cells = (shape[0] - 1, shape[1] - 1)
        if self.wrong is None:
            object.__setattr__(self, "wrong", torch.zeros(cells, dtype=torch.bool, device=self.xyz.device))
        elif self.wrong.dtype != torch.bool or self.wrong.shape != cells:
            raise ValueError(f"wrong must be a bool mask over the grid cells, of shape {cells}")
        elif (self.wrong & ~self.candidates()).any():
            raise ValueError("only a candidate can be wrong")

    @classmethod
    def from_patch(
        cls,
        patch: MeshPatch,
        current: torch.Tensor,
        extension: torch.Tensor,
        *,
        recipe: tuple = (),
        device: torch.device | str | None = None,
    ) -> "Sample":
        """A clean sample of ``patch`` with the given masks."""
        return cls(
            xyz=torch.tensor(patch.xyz, dtype=torch.float32, device=device),
            valid=torch.tensor(patch.valid, dtype=torch.bool, device=device),
            current=current.to(device=device, dtype=torch.bool),
            extension=extension.to(device=device, dtype=torch.bool),
            recipe=tuple(recipe),
            scale=patch.scale,
            origin=patch.origin,
            source=patch.source,
        )

    @property
    def shown(self) -> torch.Tensor:
        """The vertices the network sees: the current segment and the extension."""
        return self.current | self.extension

    def candidates(self) -> torch.Tensor:
        """The candidates, one per grid cell the extension adds: (rows - 1, cols - 1) bool, see :func:`candidate_cells`."""
        return candidate_cells(self.shown, self.extension)

    def patch(self) -> MeshPatch:
        """The shown vertices as a patch, for :func:`~.flatten.cut_window`."""
        return MeshPatch(
            xyz=self.xyz.detach().cpu().numpy(),
            valid=self.shown.cpu().numpy(),
            scale=self.scale,
            origin=self.origin,
            source=self.source,
        )

    def pixel_cells(self, points: PixelPoints, origin: tuple[int, int] | None = None) -> np.ndarray:
        """The grid cell every pixel of an image of the sample lies in: (rows, cols) int64, -1 without a point.

        Cell ``(r, c)`` of the sample's grid has the number ``r * (cols - 1) + c``.
        ``points`` are the image's pixel points with their ``places``; ``origin``
        is that of the patch the places are counted in, when it is a piece of
        :meth:`patch` (a :class:`~.flatten.Window`'s) and not the whole of it.
        """
        if points.places is None:
            raise ValueError("the pixels' places in the grid are needed: use pixel_points(method='direct')")
        origin = self.origin if origin is None else origin
        rows, cols = self.xyz.shape[0] - 1, self.xyz.shape[1] - 1
        places = np.where(points.valid[..., None], points.places, 0.0)
        row = np.floor(places[..., 0]).astype(np.int64) + origin[0] - self.origin[0]
        col = np.floor(places[..., 1]).astype(np.int64) + origin[1] - self.origin[1]
        return np.where(points.valid, np.clip(row, 0, rows - 1) * cols + np.clip(col, 0, cols - 1), -1)

    def moved(
        self, xyz: torch.Tensor, step: tuple[str, dict[str, Any]], *, off_sheet: torch.Tensor | None = None
    ) -> "Sample":
        """The sample with new vertex positions.

        ``off_sheet`` is a (rows, cols) mask of the vertices a corruption took
        off the sheet. Every candidate whose surface that changes becomes wrong:
        those with such a vertex as a corner, and those with one next to a
        corner, because the surface inside a cell is interpolated from its
        corners and their neighbours.
        """
        wrong = self.wrong
        if off_sheet is not None:
            near = F.max_pool2d(off_sheet[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0
            wrong = wrong | (self.candidates() & _cells_with(near.to(wrong.device), every=False))
        return replace(self, xyz=xyz, wrong=wrong, recipe=self.recipe + (step,))


def _randint(generator: torch.Generator, low: int, high: int) -> int:
    """A whole number from ``low`` to ``high``, both included."""
    return int(torch.randint(low, high + 1, (), generator=generator))


def extension_masks(
    valid: torch.Tensor,
    generator: torch.Generator,
    *,
    side: str = "right",
    start: int | None = None,
    width: int = 1,
    ragged: int = 0,
    square: bool = False,
    beyond: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(current, extension)`` for an extension grown on ``side`` of the current segment.

    The current segment ends at a border that crosses the grid: one border index
    per row for ``"right"`` and ``"left"``, per column for ``"down"`` and
    ``"up"``. ``start`` is the border's index in the middle row or column: the
    first index of the extension there, counted from the side the current segment
    is on. By default the extension starts just past the middle vertex of the
    grid, so that vertex, where an image of the sample is centred, is the last
    one of the current segment. ``ragged`` is the most the border may differ from
    one row or column to the next: 0 gives a straight line.

    The extension is every vertex outside the current segment within ``width``
    vertices of it, diagonals included, so on a ragged border some extension
    vertices touch the current segment only at a corner. Extension vertices that
    complete no cell (see :func:`candidate_cells`) are dropped.

    ``square`` keeps a single cell: one of the candidates that touches the
    current segment, drawn among those nearest the middle rows or columns, and
    of the extension only the corners of that cell. Beyond a straight border
    that is two vertices and one candidate; in a notch of a ragged border it can
    be one or three vertices, which then complete the neighbouring cells of the
    notch as well (up to four candidates).

    ``beyond`` gives the current segment every other vertex of the grid, those
    past the extension too: the extension is then a band (or one cell's
    corners) inside the surface, with the current segment on both sides.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if width < 1 or ragged < 0:
        raise ValueError("width must be at least 1 and ragged at least 0")
    rows, cols = valid.shape
    row, col = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    along, across = {
        "right": (col, row),
        "left": (cols - 1 - col, row),
        "down": (row, col),
        "up": (rows - 1 - row, col),
    }[side]
    length, lines = (cols, rows) if side in ("right", "left") else (rows, cols)
    start = length // 2 + 1 if start is None else int(start)
    walk = torch.cumsum(torch.randint(-ragged, ragged + 1, (lines,), generator=generator), dim=0)
    border = (start + walk - walk[lines // 2]).clamp(1, length - 1)
    region = along < border[across]
    near = F.max_pool2d(region[None, None].float(), 2 * width + 1, stride=1, padding=width)[0, 0] > 0
    valid = valid.cpu()
    current, extension = valid & region, valid & near & ~region
    cells = candidate_cells(current | extension, extension)
    if square:
        touching = cells & _cells_with(current, every=False)
        choices = (touching & ((across[:-1, :-1] - lines // 2).abs() <= 1)).nonzero()
        cells = torch.zeros_like(cells)
        if len(choices):
            pick = choices[_randint(generator, 0, len(choices) - 1)]
            cells[pick[0], pick[1]] = True
    extension = extension & corners_of(cells)
    if beyond:
        current = valid & ~extension
    if not current.any() or not extension.any():
        raise ValueError("no current segment or no extension: the grid has no vertices there")
    return current, extension


def draw_extension(
    valid: torch.Tensor,
    generator: torch.Generator,
    *,
    start: int | None = None,
    max_width: int = 4,
    max_ragged: int = 1,
    anywhere: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[str, dict[str, Any]]]:
    """Masks for an extension of a random shape on a random side, and the recipe step that describes it.

    The three shapes are drawn equally often, as the tracers in this repository
    produce all of them: ``"square"`` is one grid cell, ``"ragged"`` follows a
    ragged border, ``"strip"`` is whole rows or columns beyond a straight border.

    With ``anywhere`` the extension is not at the end of the surface: its
    border is drawn anywhere in the middle three fifths of the grid (``start``, when
    not given) and the current segment is on both sides of it (``beyond`` of
    :func:`extension_masks`). Where a vertex lies then says nothing about
    whether it is an extension vertex.
    """
    shape = SHAPES[_randint(generator, 0, len(SHAPES) - 1)]
    values: dict[str, Any] = {
        "shape": shape,
        "side": SIDES[_randint(generator, 0, len(SIDES) - 1)],
        "start": start,
        "width": 1 if shape == "square" else _randint(generator, 1, max_width),
        "ragged": {
            "square": _randint(generator, 0, max_ragged),
            "ragged": _randint(generator, 1, max(max_ragged, 1)),
            "strip": 0,
        }[shape],
    }
    if anywhere:  # drawn after the values above, which are the same with and without it
        if start is None:
            length = valid.shape[1] if values["side"] in ("right", "left") else valid.shape[0]
            values["start"] = _randint(generator, length // 5, max(length // 5, length - length // 5 - values["width"]))
        values["anywhere"] = True
    current, extension = extension_masks(
        valid, generator, side=values["side"], start=values["start"], width=values["width"], ragged=values["ragged"],
        square=shape == "square", beyond=anywhere,
    )
    return current, extension, ("extension", values)


def draw_sample(patch: MeshPatch, generator: torch.Generator, **options: Any) -> Sample:
    """A clean sample of ``patch`` with an extension from :func:`draw_extension` (which takes ``options``)."""
    current, extension, step = draw_extension(torch.tensor(patch.valid), generator, **options)
    return Sample.from_patch(patch, current, extension, recipe=(step,))
