"""The predictions page of the local web site: examples of a training run with the network's score for every candidate.

    python -m vesuvius.surface_verifier corrupt --scroll PHerc0172 --segment 20250917143559 --run runs/first
    # then open http://127.0.0.1:8765/predictions

:class:`PredictionApp` takes examples of a run's datasets (those it trained on,
other draws from the same scrolls, and the scroll held out), gives them to the
network, and returns one layer of each slab with, for every candidate, its
label and the network's score: the probability that the candidate is correct.
:mod:`.corruption_app` serves the page. This module needs torch (the ``models``
extra).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .corruption_app import _encode
from .dataset import collate_examples
from .metrics import binary_metrics
from .model import CandidateNet, labels_of
from .render import DisplayWindow
from .train import kind_of, load_run, to_device

PAGE = Path(__file__).with_name("prediction_app.html")
MAX_COUNT = 48  # examples in one answer
ONLY = ("all", "corrupted", "clean", "both")
ABOUT = {
    "train": "the examples the network was trained on",
    "seen": "other draws from the scrolls trained on (they can show places that training shows too)",
    "held_out": "examples of the scroll held out, which no training example shows",
}


class PredictionApp:
    """Makes what the predictions page shows from a network and named datasets.

    ``described`` is shown on the page as it is (the run's scrolls, the scroll
    held out, the epoch...).
    """

    def __init__(self, model: CandidateNet, datasets: Mapping[str, Any], *, described: Mapping[str, Any] | None = None,
                 device: torch.device | str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.datasets = dict(datasets)
        self.described = dict(described or {})
        self.device = device
        self._scored: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._asked, self._newest, self._count = 0, {}, threading.Lock()  # the number of the newest request of each client

    @classmethod
    def from_run(cls, out_dir: str | Path, *, device: torch.device | str | None = None, **options: Any) -> "PredictionApp":
        """The app of the ``train`` run written in ``out_dir``. ``options`` are those of :func:`~.train.load_run`."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, datasets, described = load_run(out_dir, device=device, **options)
        return cls(model, datasets, described={**described, "run": str(out_dir)}, device=device)

    def run(self) -> dict:
        """What the page shows about the run, and the datasets it can take examples from."""
        described = {name: value for name, value in self.described.items() if name not in ("record", "offsets", "model")}
        return {
            "described": described,
            "sets": [{"name": name, "length": len(dataset), "about": ABOUT.get(name, "")} for name, dataset in self.datasets.items()],
            "image": self.described.get("image") or ("cells" if "cell_wrong" in next(iter(self.datasets.values()))[0] else "scale"),
            "max_count": MAX_COUNT,
        }

    def predictions(self, request: dict) -> dict:
        """Examples with their scores for ``request``, or ``{"error": why}``.

        Requests are answered one at a time. One that names its ``client`` gives
        way to a newer request of the same client: it stops at its next example
        and answers ``{"replaced": True}``, so that a page whose choice changed
        does not wait for the answer to its old choice.
        """
        client = request.get("client")
        with self._count:
            self._asked += 1
            number = self._asked
            if client is not None:
                self._newest[str(client)] = number
        try:
            with self._lock:
                return self._predictions(request, lambda: client is not None and self._newest[str(client)] != number)
        except (ValueError, TypeError, RuntimeError, LookupError) as exc:
            return {"error": str(exc)}

    @torch.no_grad()
    def _score(self, name: str, index: int) -> dict[str, Any]:
        key = (name, index)
        if key in self._scored:
            self._scored.move_to_end(key)
            return self._scored[key]
        item = self.datasets[name][index]
        batch = self.model.prepared(collate_examples([item]))  # with every square as a candidate, for a network that judges them all
        prediction = self.model(to_device(batch, self.device))
        correct = labels_of(batch).cpu()
        probability = prediction.probability().cpu()
        loss = torch.nn.functional.binary_cross_entropy(probability.double(), correct.double())
        cols = int(item["grid"][1])  # the columns of cells of the block
        origin = item["origin"].tolist()
        cells = prediction.candidates.cell.cpu()
        scored = {
            "image": item["image"].numpy(),
            "known": item["known"].numpy(),
            "candidate": batch["candidate"][0].numpy(),
            "cell": item["cell"].numpy(),
            "window": DisplayWindow.from_values(item["image"][:, item["known"]].numpy()),
            "candidates": [
                {"cell": int(cell), "row": int(origin[0] + cell // cols), "col": int(origin[1] + cell % cols),
                 "score": float(score), "correct": bool(label)}
                for cell, score, label in zip(cells.tolist(), probability.tolist(), correct.tolist())
            ],
            "corrupted": bool(item["corrupted"]),
            "scroll": batch["scroll"][0],
            "segment": batch["segment"][0],
            "kind": kind_of(batch["recipe"][0], bool(item["corrupted"])),
            "recipe": [[step, {key: value for key, value in values.items() if isinstance(value, (int, float, str, bool)) or value is None}]
                       for step, values in batch["recipe"][0]],
            "loss": float(loss),
        }
        self._scored[key] = scored
        while len(self._scored) > MAX_COUNT:
            self._scored.popitem(last=False)
        return scored

    def _predictions(self, request: dict, replaced: Any = lambda: False) -> dict:
        name = request.get("set") or next(iter(self.datasets))
        if name not in self.datasets:
            raise ValueError(f"set must be one of {sorted(self.datasets)}, got {name!r}")
        only = request.get("only", "all")
        if only not in ONLY:
            raise ValueError(f"only must be one of {ONLY}, got {only!r}")
        dataset = self.datasets[name]
        count = min(MAX_COUNT, max(1, int(request.get("count") or 12)))
        first = min(len(dataset) - 1, max(0, int(request.get("first") or 0)))
        asked = request.get("layer")  # None: the middle layer
        layers = None

        examples, index = [], first
        while index < len(dataset) and len(examples) < count and index - first < 12 * count:
            if replaced():
                return {"replaced": True}
            scored = self._score(name, index)
            index += 1
            kinds = {candidate["correct"] for candidate in scored["candidates"]}
            if (only == "corrupted" and not scored["corrupted"]) or (only == "clean" and scored["corrupted"]) or (only == "both" and len(kinds) < 2):
                continue
            layers = scored["image"].shape[0]
            layer = layers // 2 if asked is None else min(layers - 1, max(0, int(asked)))
            examples.append({
                "index": index - 1,
                "shape": list(scored["image"].shape[1:]),
                "layer": _encode(scored["window"].to_uint8(scored["image"][layer])),
                "known": _encode(scored["known"].astype(np.uint8)),
                "candidate": _encode(scored["candidate"].astype(np.uint8)),
                "cell": _encode(scored["cell"].astype("<i4")),
                **{key: scored[key] for key in ("candidates", "corrupted", "scroll", "segment", "kind", "recipe", "loss")},
            })
        score = torch.tensor([candidate["score"] for example in examples for candidate in example["candidates"]])
        label = torch.tensor([candidate["correct"] for example in examples for candidate in example["candidates"]], dtype=torch.bool)
        measures = binary_metrics(score, label) if len(score) else {}
        return {
            "set": name,
            "length": len(dataset),
            "first": first,
            "next": index,  # where to go on from
            "only": only,
            "layers": layers,
            "examples": examples,
            # NaN (a measure with nothing to count) is not JSON: it is left out.
            "measures": {key: value for key, value in measures.items() if value == value},
        }
