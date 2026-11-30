"""A network that gives, for every candidate an image shows, the probability that it is correct.

:class:`CandidateNet` takes a batch of :mod:`.dataset` and returns one logit per
candidate; its sigmoid is the probability that the candidate is correct. The
correct candidates are the positive labels and the wrong ones (those a
corruption moved) the negative labels. A candidate is one grid cell of the
extension. The pixels that show it are those
with its number in ``cell`` where ``candidate`` is True, so the same network
serves both ways of drawing the image: with ``image="cells"`` a candidate is a
block of pixels, with ``image="scale"`` a region of any shape.

:func:`candidates_of` lists the candidates of a batch in a fixed order (by
example, then by cell number) and :func:`labels_of` gives their labels in that
order. This module needs torch and torchvision (the ``models`` extra).
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import BasicBlock


class Candidates(NamedTuple):
    """The candidates a batch shows, ordered by example and then by cell number.

    ``example`` (n,) is the place in the batch of each candidate's example and
    ``cell`` (n,) its cell number. ``of_pixel`` (m,) gives, for every pixel
    where ``candidate`` is True (in the order of ``candidate.nonzero()``), the
    place of its candidate in that list.
    """

    example: torch.Tensor
    cell: torch.Tensor
    of_pixel: torch.Tensor

    def __len__(self) -> int:
        return int(self.example.numel())


def candidates_of(cell: torch.Tensor, candidate: torch.Tensor) -> Candidates:
    """The candidates shown by a batch's ``cell`` (batch, rows, cols) int64 and ``candidate`` (batch, rows, cols) bool."""
    span = int(cell.max()) + 1 if cell.numel() else 1
    example = torch.arange(cell.shape[0], device=cell.device)[:, None, None].expand_as(cell)
    key = (example * span + cell)[candidate]
    shown, of_pixel = torch.unique(key, return_inverse=True)
    return Candidates(shown // span, shown % span, of_pixel)


def labels_of(batch: Mapping[str, Any], candidates: Candidates | None = None) -> torch.Tensor:
    """(n,) bool, True for the correct candidates and False for the wrong ones, in the order of :func:`candidates_of`."""
    if candidates is None:
        candidates = candidates_of(batch["cell"], batch["candidate"])
    correct = torch.ones(len(candidates), dtype=torch.bool, device=batch["cell"].device)
    correct[candidates.of_pixel[batch["wrong"][batch["candidate"]]]] = False
    return correct


def inputs_of(image: torch.Tensor, known: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
    """What the network reads: (batch, layers + 2, rows, cols) float32.

    The slab of each example with the mean 0 and the standard deviation 1 over
    its known pixels (so scans with other value ranges read alike) and 0 where
    it is not known, then ``known`` and ``candidate`` as two more channels.
    """
    mask = known[:, None].to(image.dtype)
    count = (mask.sum(dim=(1, 2, 3), keepdim=True) * image.shape[1]).clamp_min(1.0)
    mean = (image * mask).sum(dim=(1, 2, 3), keepdim=True) / count
    spread = (((image - mean) * mask) ** 2).sum(dim=(1, 2, 3), keepdim=True) / count
    slab = (image - mean) / (spread.sqrt() + 1e-6) * mask
    return torch.cat([slab, mask, candidate[:, None].to(image.dtype)], dim=1)


def every_square(batch: Mapping[str, Any]) -> dict[str, Any]:
    """The batch with every square that has a surface as a candidate.

    Nothing then says which squares are the current segment and which its
    extension: the two mask channels of :func:`inputs_of` are the same, there
    is one output per square with a surface, and :func:`labels_of` gives True
    for every square but the wrong ones.
    """
    return {**batch, "candidate": batch["known"]}


class Prediction(NamedTuple):
    """One ``logits`` (n,) value per candidate of ``candidates``; its sigmoid is the probability that it is correct."""

    logits: torch.Tensor
    candidates: Candidates

    def probability(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)


class CandidateNet(nn.Module):
    """A small residual network with one output per candidate.

    The layers of the slab are the channels of 2D convolutions. Residual stages
    at 1/2, 1/4 and 1/8 of the image size (two blocks each) are merged back to
    the full size, the result is averaged over the pixels of each candidate,
    and two linear layers give the candidate's logit. Group normalisation is
    used, so an example's outputs do not depend on the other examples of its
    batch. ``config`` holds the arguments, to rebuild the network from a file.

    With ``every_square=True`` there are no candidates for the network: it
    reads its batches through :func:`every_square`, so it sees the slab and
    where there is a surface only, and gives one output for every square that
    has a surface, those of the current segment too. :meth:`prepared` gives
    the batch as the network reads it; labels and measures must be taken from
    that batch.
    """

    def __init__(self, layers: int, *, width: int = 32, stages: int = 3, blocks: int = 2, features: int = 64,
                 every_square: bool = False) -> None:
        super().__init__()
        self.config = dict(layers=layers, width=width, stages=stages, blocks=blocks, features=features, every_square=bool(every_square))

        def norm(channels: int) -> nn.Module:
            return nn.GroupNorm(8, channels)

        self.stem = nn.Sequential(nn.Conv2d(layers + 2, width, 3, padding=1, bias=False), norm(width), nn.ReLU(inplace=True))
        self.stages = nn.ModuleList()
        widths = [width]
        for stage in range(stages):
            wide = width * 2 ** (stage + 1)
            down = nn.Sequential(nn.Conv2d(widths[-1], wide, 1, stride=2, bias=False), norm(wide))
            layers_of_stage = [BasicBlock(widths[-1], wide, stride=2, downsample=down, norm_layer=norm)]
            layers_of_stage += [BasicBlock(wide, wide, norm_layer=norm) for _ in range(blocks - 1)]
            self.stages.append(nn.Sequential(*layers_of_stage))
            widths.append(wide)
        self.merge = nn.ModuleList(nn.Conv2d(wide, features, 1) for wide in widths)
        self.smooth = nn.Sequential(nn.Conv2d(features, features, 3, padding=1, bias=False), norm(features), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(features, features), nn.ReLU(inplace=True), nn.Linear(features, 1))

    def features(self, image: torch.Tensor, known: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """(batch, features, rows, cols): what the network knows at every pixel."""
        maps = [self.stem(inputs_of(image, known, candidate))]
        for stage in self.stages:
            maps.append(stage(maps[-1]))
        merged = self.merge[-1](maps[-1])
        for lateral, finer in zip(reversed(self.merge[:-1]), reversed(maps[:-1])):
            merged = F.interpolate(merged, size=finer.shape[-2:], mode="bilinear", align_corners=False) + lateral(finer)
        return self.smooth(merged)

    def prepared(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """The batch as this network reads it: see :func:`every_square`. Preparing a batch twice changes nothing."""
        return every_square(batch) if self.config["every_square"] else batch

    def forward(self, batch: Mapping[str, Any]) -> Prediction:
        batch = self.prepared(batch)
        candidates = candidates_of(batch["cell"], batch["candidate"])
        features = self.features(batch["image"], batch["known"], batch["candidate"])
        of_pixels = features.permute(0, 2, 3, 1)[batch["candidate"]]  # (m, features)
        total = torch.zeros(len(candidates), of_pixels.shape[1], dtype=of_pixels.dtype, device=of_pixels.device)
        total.index_add_(0, candidates.of_pixel, of_pixels)
        pixels = torch.bincount(candidates.of_pixel, minlength=len(candidates)).clamp_min(1)
        return Prediction(self.head(total / pixels[:, None]).squeeze(1), candidates)
