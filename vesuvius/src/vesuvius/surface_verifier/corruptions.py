"""Corruptions: ways of moving a sample's extension so that it no longer follows the sheet.

A corruption is a small frozen dataclass called as ``corruption(sample, generator)``.
It returns a new :class:`~.sample.Sample` in which vertices of the extension have
moved, the candidates they are corners of are labelled wrong, and the values it
drew are added to the recipe. It never touches the current segment, the vertices
that are not shown, or any mask.

Every corruption measures an extension vertex from its *base*: the nearest vertex
of the current segment, counted in grid rows and columns. That works for an
extension of any shape on any side.

Two settings are shared by the corruptions:

* ``share``: the range of the share of the extension that is corrupted. Below 1,
  only a compact part of the extension moves (the vertices nearest a random one),
  so a sample holds right and wrong candidates side by side.
* ``vary``: how much the amount differs across the extension. Each vertex gets
  the drawn amount times a factor between 1 and ``1 + vary`` that changes
  smoothly over the grid, so the drawn amount is the smallest one; 0 gives
  every vertex the same amount.

``direction`` fixes the side an amount is drawn on (1 or -1) instead of drawing
it (0), and :func:`corrupt_at` applies a corruption to chosen candidates, for
looking at one corruption at one place.

``wrong=False`` on a corruption makes it leave the labels alone, for moves that
are to be used as augmentation rather than as negatives. :class:`Displace` is an
augmentation only: it moves every vertex a little and never sets a label.
:class:`Sometimes` applies any of them with a probability.

The interpolation of the vertex grid (points and normals) is ``vc_reader``'s. This
module needs torch (the ``models`` extra).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
import vc_reader.torch as vc_torch

from .sample import Sample, corners_of

_NUDGE = 1e-3  # of a grid cell: enough to ask for the surface patch on the other side of a vertex


class CannotApply(ValueError):
    """The corruption has no meaning on this sample; the caller draws again."""


def _uniform(generator: torch.Generator, low: float, high: float) -> float:
    return float(low + (high - low) * torch.rand((), generator=generator))


def _sign(generator: torch.Generator, direction: int = 0) -> float:
    """1 or -1: ``direction`` when it is not 0, drawn otherwise."""
    if direction:
        return 1.0 if direction > 0 else -1.0
    return 1.0 if float(torch.rand((), generator=generator)) < 0.5 else -1.0


def surface_at(xyz: torch.Tensor, valid: torch.Tensor, places: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Point and unit normal of the vertex grid at fractional ``(row, col)`` places, and where it has surface.

    ``places`` is (count, 2). A place on a vertex belongs to up to four surface
    patches; the first one that exists is used, so a vertex next to a missing
    one still gets its normal.
    """
    nudges = torch.tensor(
        [[0.0, 0.0], [-_NUDGE, 0.0], [0.0, -_NUDGE], [-_NUDGE, -_NUDGE]], dtype=torch.float32, device=places.device
    )
    queries = (places.float()[None] + nudges[:, None]).clamp(min=0.0).reshape(1, -1, 2)
    points, down, right, found = vc_torch.surface_points(xyz[None], valid[None], queries)
    count = len(places)
    points, down, right = (values.reshape(4, count, 3) for values in (points, down, right))
    found = found.reshape(4, count)
    first = found.float().argmax(dim=0)
    take = lambda values: values[first, torch.arange(count, device=places.device)]
    normal = torch.linalg.cross(take(right), take(down))
    length = normal.norm(dim=-1, keepdim=True)
    found = take(found) & (length[:, 0] > 0)
    return take(points), normal / length.clamp(min=1e-12), found


def _smooth_field(shape: tuple[int, int], channels: int, generator: torch.Generator, smooth: int) -> torch.Tensor:
    """A smooth random field over the grid: (rows, cols, channels), independent values every ``smooth`` vertices."""
    coarse = torch.randn(1, channels, shape[0] // smooth + 2, shape[1] // smooth + 2, generator=generator)
    return F.interpolate(coarse, size=tuple(shape), mode="bicubic", align_corners=True)[0].permute(1, 2, 0)


def bases(sample: Sample) -> tuple[torch.Tensor, torch.Tensor]:
    """The (row, col) of every extension vertex, and of its base in the current segment."""
    extension, current = sample.extension.nonzero(), sample.current.nonzero()
    if not len(extension) or not len(current):
        raise CannotApply("the sample has no extension or no current segment")
    nearest = torch.cdist(extension.float(), current.float()).argmin(dim=1)
    return extension, current[nearest]


def _part(
    sample: Sample, generator: torch.Generator, share: tuple[float, float], vary: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """The extension vertices to corrupt, their bases, each one's factor on the amount, and the values drawn."""
    extension, base = bases(sample)
    values: dict = {}
    drawn = _uniform(generator, *share) if share[0] < share[1] else float(share[0])
    if drawn < 1.0:
        count = max(1, round(drawn * len(extension)))
        seed = extension[int(torch.randint(len(extension), (), generator=generator))]
        keep = (extension - seed).float().norm(dim=1).argsort(stable=True)[:count].sort().values
        extension, base = extension[keep], base[keep]
        values["share"] = count / float(sample.extension.sum())
    factor = torch.ones(len(extension), dtype=sample.xyz.dtype, device=sample.xyz.device)
    if vary > 0:
        field = _at(_smooth_field(sample.valid.shape, 1, generator, 4)[..., 0], extension.cpu())
        field = (field - field.min()) / (field.max() - field.min()).clamp(min=1e-12)
        factor = (1.0 + float(vary) * field).to(sample.xyz)
        values["vary"] = float(vary)
    return extension, base, factor, values


def _at(values: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    return values[places[:, 0], places[:, 1]]


def _moved(sample: Sample, places: torch.Tensor, points: torch.Tensor, name: str, values: dict, wrong: bool) -> Sample:
    xyz = sample.xyz.clone()
    xyz[places[:, 0], places[:, 1]] = points.to(xyz.dtype)
    off_sheet = None
    if wrong:
        off_sheet = torch.zeros_like(sample.valid)
        off_sheet[places[:, 0], places[:, 1]] = True
    return sample.moved(xyz, (name, values), off_sheet=off_sheet)


@dataclass(frozen=True)
class Hinge:
    """The extension leaves the sheet at an angle, turning about where it meets the current segment.

    Each corrupted vertex turns about its base, around the direction that lies
    in the sheet across the line from the base to it. A vertex ``d`` voxels from
    its base moves ``d * sin(angle)`` off the sheet and stays ``d`` from the base.

    ``angle`` is the range in degrees, drawn to either side of the sheet. The
    angle is raised where needed so that the vertex that moves most moves at
    least ``least`` voxels off the sheet. ``share``, ``vary`` and ``direction``:
    see the module.
    """

    angle: tuple[float, float] = (5.0, 30.0)
    least: float = 4.0
    share: tuple[float, float] = (1.0, 1.0)
    vary: float = 0.0
    wrong: bool = True
    direction: int = 0

    def __call__(self, sample: Sample, generator: torch.Generator) -> Sample:
        places, base, factor, values = _part(sample, generator, self.share, self.vary)
        _, normal, found = surface_at(sample.xyz, sample.valid, base)
        if not found.all():
            raise CannotApply("the current segment has no surface normal where the extension meets it")
        origin = _at(sample.xyz, base)
        arm = _at(sample.xyz, places) - origin
        axis = torch.linalg.cross(arm, normal)
        length = axis.norm(dim=-1, keepdim=True)
        if (length < 1e-6).any():
            raise CannotApply("an extension vertex lies straight above its base")
        axis = axis / length
        reach = (self.least / arm.norm(dim=-1)).clamp(max=1.0)
        needed = math.degrees(float((torch.asin(reach) / factor).min()))
        low = max(float(self.angle[0]), needed)
        angle = _sign(generator, self.direction) * _uniform(generator, low, max(float(self.angle[1]), low))
        turn = (math.radians(angle) * factor)[:, None]
        points = origin + arm * torch.cos(turn) + torch.linalg.cross(axis, arm) * torch.sin(turn)
        return _moved(sample, places, points, "Hinge", {"angle": angle, **values}, self.wrong)


@dataclass(frozen=True)
class Shift:
    """The extension lies beside the sheet: every corrupted vertex moves along its normal.

    ``distance`` is the range in voxels, drawn to either side of the sheet.
    ``share``, ``vary`` and ``direction``: see the module.
    """

    distance: tuple[float, float] = (4.0, 12.0)
    share: tuple[float, float] = (1.0, 1.0)
    vary: float = 0.0
    wrong: bool = True
    direction: int = 0

    def __call__(self, sample: Sample, generator: torch.Generator) -> Sample:
        places, _, factor, values = _part(sample, generator, self.share, self.vary)
        _, normal, found = surface_at(sample.xyz, sample.valid, places)
        if not found.all():
            raise CannotApply("an extension vertex has no surface normal")
        distance = _sign(generator, self.direction) * _uniform(generator, *self.distance)
        points = _at(sample.xyz, places) + (distance * factor)[:, None] * normal
        return _moved(sample, places, points, "Shift", {"distance": distance, **values}, self.wrong)


@dataclass(frozen=True)
class Stretch:
    """The extension stays on the sheet but is too long or too short.

    Each corrupted vertex slides along the surface, away from its base or
    towards it: its place in the grid, measured from the base, is multiplied by
    ``1 + amount`` and its point is read from the grid there. ``amount`` is the
    range of that fraction, drawn longer or shorter. ``share``, ``vary`` and
    ``direction``: see the module.
    """

    amount: tuple[float, float] = (0.1, 0.3)
    share: tuple[float, float] = (1.0, 1.0)
    vary: float = 0.0
    wrong: bool = True
    direction: int = 0

    def __call__(self, sample: Sample, generator: torch.Generator) -> Sample:
        places, base, factor, values = _part(sample, generator, self.share, self.vary)
        amount = _sign(generator, self.direction) * _uniform(generator, *self.amount)
        target = base + (1.0 + amount * factor)[:, None] * (places - base).float()
        points, _, found = surface_at(sample.xyz, sample.valid, target)
        if not found.all():
            raise CannotApply("the stretched extension reaches past the surface")
        return _moved(sample, places, points, "Stretch", {"amount": amount, **values}, self.wrong)


def corrupt_at(change, sample: Sample, generator: torch.Generator, candidates: torch.Tensor) -> Sample:
    """``change`` applied to the chosen ``candidates`` only: the extension vertices at their corners move.

    ``candidates`` is a (rows - 1, cols - 1) mask over the grid cells. The rest of
    the extension stays where it is, and the labels and the recipe of ``sample``
    are kept, so corruptions can be applied one after the other at different places.
    """
    chosen = corners_of(candidates.to(sample.extension.device) & sample.candidates()) & sample.extension
    if not chosen.any():
        raise CannotApply("none of the chosen cells is a candidate")
    out = change(replace(sample, extension=chosen, wrong=None, recipe=()), generator)
    moved = (out.xyz != sample.xyz).any(dim=-1)
    return sample.moved(out.xyz, out.recipe[-1], off_sheet=moved if out.wrong.any() else None)


@dataclass(frozen=True)
class OneOf:
    """One of ``choices``, drawn with ``weights`` (equal by default)."""

    choices: tuple
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "choices", tuple(self.choices))
        if not self.choices:
            raise ValueError("OneOf needs at least one choice")
        if self.weights is not None and len(self.weights) != len(self.choices):
            raise ValueError("OneOf needs one weight per choice")

    def __call__(self, sample: Sample, generator: torch.Generator) -> Sample:
        weights = torch.tensor(self.weights or [1.0] * len(self.choices), dtype=torch.float64)
        return self.choices[int(torch.multinomial(weights, 1, generator=generator))](sample, generator)


@dataclass(frozen=True)
class Displace:
    """Every vertex moves a little, whatever the labels: an augmentation, not a corruption.

    Published segments were put on an even grid after tracing, so their vertices
    lie on the traced surface but are not the tracer's own; a tracer's vertices
    are within about a voxel of that surface and less evenly spaced. This move
    keeps a network from relying on that evenness.

    The displacement is a smooth random field: independent 3D vectors every
    ``smooth`` vertices, interpolated in between, scaled so that the largest
    move is a size drawn from ``size`` (voxels). No label changes.
    """

    size: tuple[float, float] = (0.0, 1.0)
    smooth: int = 4

    def __call__(self, sample: Sample, generator: torch.Generator) -> Sample:
        size = _uniform(generator, *self.size)
        field = _smooth_field(sample.valid.shape, 3, generator, self.smooth)
        field = field * (size / float(field.norm(dim=-1).max().clamp(min=1e-12)))
        return sample.moved(sample.xyz + field.to(sample.xyz), ("Displace", {"size": size}))


@dataclass(frozen=True)
class Sometimes:
    """``change`` with the given ``probability``, otherwise the sample as it is."""

    change: object
    probability: float = 0.5

    def __call__(self, sample: Sample, generator: torch.Generator) -> Sample:
        if float(torch.rand((), generator=generator)) < self.probability:
            return self.change(sample, generator)
        return sample
