"""Scoring the candidates of a tracer with a trained network.

A tracer has a current segment and an extension it proposes. It gives both as
a :class:`~.sample.Sample` (the vertices around the place to judge, and which
of them are the current segment and which the extension) and gets, for every
candidate the network's image shows, the probability that it is correct::

    judge = Judge.from_run("runs/scale")                      # a folder written by ``train``
    renderer = Renderer(volume, RenderSettings(offsets=judge.offsets))
    sample = Sample.from_patch(patch, current, extension)     # patch: a MeshPatch of the tracer's vertices
    for (row, col), probability in judge(sample, renderer).items():
        ...                                                   # cell (row, col) of the patch's grid

The image is made exactly as for training (:func:`~.examples.example_of`): it
is centred on the middle vertex of the patch, so the patch is cut around the
place to judge, :func:`~.examples.block_half` vertices each way.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch

from .dataset import collate_examples, item_of
from .examples import ExampleSettings, PointRenderer, block_half, example_of
from .model import CandidateNet
from .sample import Sample
from .train import example_settings, load, to_device


class Judge:
    """A trained network with the settings its images were made with.

    ``offsets`` are the layers of the slab along the normal, in voxels: the
    renderer given to a call must read these layers.
    """

    def __init__(self, model: CandidateNet, settings: ExampleSettings, offsets: Sequence[float], *,
                 device: torch.device | str = "cpu") -> None:
        if len(offsets) != model.config["layers"]:
            raise ValueError(f"the network reads {model.config['layers']} layers, got {len(offsets)} offsets")
        self.model, self.settings, self.offsets, self.device = model.to(device).eval(), settings, tuple(float(o) for o in offsets), device

    @classmethod
    def from_run(cls, out_dir: str | Path, *, checkpoint: str = "model.pt", device: torch.device | str | None = None) -> "Judge":
        """The judge of the ``train`` run in ``out_dir`` (``checkpoint``: ``model.pt``, the last epoch, or ``best.pt``)."""
        out_dir = Path(out_dir)
        described = json.loads((out_dir / "run.json").read_text())
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load(out_dir / checkpoint, device)
        return cls(model, example_settings(described["image"], described.get("anywhere", False)), described["offsets"], device=device)

    def half(self, spacing: float) -> int:
        """How many vertices each way around the place to judge the patch of a sample needs; ``spacing`` is their distance in voxels."""
        return block_half(self.settings, spacing)

    @torch.no_grad()
    def __call__(self, sample: Sample, renderer: PointRenderer) -> dict[tuple[int, int], float]:
        """The probability that each candidate is correct, by its cell ``(row, col)`` of the sample's grid.

        Cell ``(row, col)`` has the vertices ``(row, col)`` to ``(row + 1, col + 1)``
        as corners. Only the candidates the image shows are judged (for a
        network trained to judge every square: every square with a surface).
        The answer is empty when the place cannot be drawn: the surface cannot
        be laid flat there, or the image shows no candidate.
        """
        example = example_of(sample, renderer, self.settings)
        if example is None:
            return {}
        batch = to_device(collate_examples([item_of(0, example, "")]), self.device)
        prediction = self.model(batch)
        cols = sample.wrong.shape[1]  # cells in a row of the grid
        return {(cell // cols, cell % cols): float(probability)
                for cell, probability in zip(prediction.candidates.cell.tolist(), prediction.probability().tolist())}
