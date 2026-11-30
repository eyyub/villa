"""A local web page for applying corruptions to chosen candidates and looking at the slabs they give.

    python -m vesuvius.surface_verifier corrupt --scroll PHerc0172 --segment 20250917143559

The page shows one sample of the segment three times, side by side: the clean
example, the example after the corruptions applied on the page, and the
difference between the two. Each is the slab the network would receive (one
layer per offset along the surface normal), shown layer by layer, cut across its
thickness, and as a 3D volume.

:class:`CorruptionApp` turns a request from the page into those slabs with the
same code that makes training examples (:func:`~.examples.example_of`), so what
the page shows is what a network would be given. :func:`serve` is the HTTP
server; it uses the standard library only. This module needs torch (the
``models`` extra).
"""

from __future__ import annotations

import base64
import json
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .corruptions import Displace, Hinge, Shift, Stretch, corrupt_at
from .examples import Example, ExampleSettings, PointRenderer, block_at, block_half, draw_block, example_of
from .flatten import flatten, left_out
from .geometry import MeshPatch
from .render import DisplayWindow
from .sample import Sample, extension_masks

PAGE = Path(__file__).with_name("corruption_app.html")
NO_RUN = "no training run was given: start the site with --run and the folder of a run of the train command"
MAX_LAYERS = 65

# The two ways of drawing the image, both 240 x 240 pixels (see ExampleSettings).
IMAGES: dict[str, dict[str, Any]] = {
    "cells": dict(image="cells", cells=(12, 12), per_cell=20),
    "scale": dict(image="scale", shape=(240, 240), step=1.0),
}


def _seeded(seed: Any) -> torch.Generator:
    return torch.Generator().manual_seed(int(seed))


def _encode(values: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(values).tobytes()).decode("ascii")


def change_of(step: dict) -> Callable[[Sample, torch.Generator], Sample]:
    """The corruption a step of the page asks for.

    ``amount`` is signed and exact: degrees for a hinge, voxels for a shift, the
    fraction of length for a stretch. ``vary`` is as in :mod:`.corruptions`.
    """
    amount, vary = float(step.get("amount", 0.0)), float(step.get("vary", 0.0))
    size, direction = abs(amount), (1 if amount >= 0 else -1)
    kind = step.get("kind")
    if kind == "Hinge":
        return Hinge(angle=(size, size), least=float(step.get("least", 0.0)), vary=vary, direction=direction)
    if kind == "Shift":
        return Shift(distance=(size, size), vary=vary, direction=direction)
    if kind == "Stretch":
        return Stretch(amount=(size, size), vary=vary, direction=direction)
    raise ValueError(f"unknown corruption {kind!r}: use Hinge, Shift or Stretch")


class CorruptionApp:
    """Makes what the page shows from one segment.

    ``patch`` is the segment's whole vertex grid and ``renderer_for(offsets)``
    gives what reads the CT for those layer offsets (a :class:`~.render.Renderer`).
    """

    def __init__(self, patch: MeshPatch, renderer_for: Callable[[tuple[float, ...]], PointRenderer], *, name: str = ""):
        self.patch = patch
        self.name = name
        self._renderer_for = renderer_for
        self._renderers: dict[tuple[float, ...], PointRenderer] = {}
        self._clean: OrderedDict[str, tuple[Sample, Example]] = OrderedDict()
        self._lock = threading.Lock()

    def segment(self) -> dict:
        """The segment's name, its grid, and which of its vertices exist (for the page's map)."""
        valid = np.asarray(self.patch.valid, dtype=np.uint8)
        return {
            "name": self.name,
            "shape": list(valid.shape),
            "spacing": 1.0 / float(self.patch.scale[0]),
            "valid": _encode(valid),
            "max_layers": MAX_LAYERS,
        }

    def scene(self, request: dict) -> dict:
        """The clean and the corrupted example for ``request``, or ``{"error": why}``."""
        try:
            with self._lock:
                return self._scene(request)
        except ValueError as exc:  # a CannotApply is one
            return {"error": str(exc)}

    def _renderer(self, offsets: tuple[float, ...]) -> PointRenderer:
        if offsets not in self._renderers:
            self._renderers[offsets] = self._renderer_for(offsets)
        return self._renderers[offsets]

    def _scene(self, request: dict) -> dict:
        image = request.get("image", "cells")
        if image not in IMAGES:
            raise ValueError(f"image must be one of {sorted(IMAGES)}, got {image!r}")
        settings = ExampleSettings(**IMAGES[image], check=False)
        layers = min(MAX_LAYERS, max(1, int(request.get("layers", 33)))) | 1  # an odd number: one layer is on the sheet
        spacing = float(request.get("spacing", 1.0))
        if not spacing > 0:
            raise ValueError("the distance between layers must be positive")
        offsets = tuple((index - layers // 2) * spacing for index in range(layers))
        renderer = self._renderer(offsets)

        # One block for both ways of drawing, so that changing the way keeps the sample and its steps.
        spacing_of_grid = 1.0 / float(self.patch.scale[0])
        half = max(block_half(ExampleSettings(**options), spacing_of_grid) for options in IMAGES.values())
        place = request.get("place") or {}
        if "row" in place and "col" in place:
            block = block_at(self.patch, (int(place["row"]), int(place["col"])), half=half)
        else:
            block = draw_block(self.patch, _seeded(place.get("seed", 0)), half=half)
        options = request.get("extension") or {}
        current, extension = extension_masks(
            torch.tensor(block.valid), _seeded(options.get("seed", 0)), side=options.get("side", "right"),
            width=int(options.get("width", 3)), ragged=int(options.get("ragged", 0)), square=bool(options.get("square", False)),
        )
        clean = Sample.from_patch(block, current, extension)

        corrupted, steps = clean, []
        rows, cols = clean.wrong.shape
        for number, step in enumerate(request.get("steps") or [], start=1):
            chosen = clean.candidates()
            if step.get("cells"):  # absolute (row, col) of grid cells of the segment
                chosen = torch.zeros(rows, cols, dtype=torch.bool)
                for row, col in step["cells"]:
                    r, c = int(row) - block.origin[0], int(col) - block.origin[1]
                    if 0 <= r < rows and 0 <= c < cols:
                        chosen[r, c] = True
            before = corrupted
            try:
                corrupted = corrupt_at(change_of(step), corrupted, _seeded(step.get("seed", 0)), chosen)
            except ValueError as exc:
                raise ValueError(f"step {number} ({step.get('kind')}): {exc}") from exc
            move = (corrupted.xyz - before.xyz).norm(dim=-1)
            moved = move[move > 0]
            steps.append({
                "kind": corrupted.recipe[-1][0],
                "values": {name: float(value) for name, value in corrupted.recipe[-1][1].items()},
                "vertices": int(moved.numel()),
                "least_move": float(moved.min()) if moved.numel() else 0.0,
                "most_move": float(moved.max()) if moved.numel() else 0.0,
                "wrong": int(corrupted.wrong.sum()),
            })

        displace = request.get("displace") or {}
        size = float(displace.get("size", 0.0))
        if size > 0:  # the same augmentation on both, as in training
            augment = Displace(size=(size, size))
            clean = augment(clean, _seeded(displace.get("seed", 0)))
            corrupted = augment(corrupted, _seeded(displace.get("seed", 0)))

        key = json.dumps([image, offsets, list(block.origin), options, [size, displace.get("seed", 0)]], sort_keys=True)
        if key in self._clean:
            self._clean.move_to_end(key)
            clean_example = self._clean[key][1]
        else:
            clean_example = example_of(clean, renderer, settings)
            if clean_example is None:
                raise ValueError("no image can be made of this sample: it shows no candidate, or its middle has no surface")
            self._clean[key] = (clean, clean_example)
            while len(self._clean) > 4:
                self._clean.popitem(last=False)
        corrupted_example = example_of(corrupted, renderer, settings) if steps else clean_example
        if corrupted_example is None:
            raise ValueError("no image can be made of the corrupted sample: it cannot be laid flat, or shows no candidate")

        window = DisplayWindow.from_values(clean_example.image[:, clean_example.known].numpy())
        result = {
            "key": key,
            "image": image,
            "shape": list(clean_example.image.shape),
            "offsets": list(offsets),
            "grid": [rows, cols],
            "origin": [int(block.origin[0]), int(block.origin[1])],
            "middle": [int(block.origin[0]) + half, int(block.origin[1]) + half],
            "block": 2 * half + 1,
            "window": [window.low, window.high],
            "steps": steps,
            "corrupted": self._pack(corrupted, corrupted_example, window),
        }
        if request.get("have") != key:
            result["clean"] = self._pack(clean, clean_example, window)
        return result

    @staticmethod
    def _pack(sample: Sample, example: Example, window: DisplayWindow) -> dict:
        patch = sample.patch()
        labels = example.labels()
        return {
            "slab": _encode(window.to_uint8(example.image.numpy())),
            "known": _encode(example.known.numpy().astype(np.uint8)),
            "candidate": _encode(example.candidate.numpy().astype(np.uint8)),
            "wrong": _encode(example.wrong.numpy().astype(np.uint8)),
            "cell": _encode(example.cell.numpy().astype("<i4")),
            "candidates": len(labels),
            "wrong_candidates": sum(labels.values()),
            # Why training would leave this sample out, if it would (checked on the whole block).
            "left_out": left_out(patch.xyz, patch.valid, flatten(patch.xyz, patch.valid)),
        }


def make_handler(app: CorruptionApp, predictions: Any = None) -> type[BaseHTTPRequestHandler]:
    """The site's request handler: the corruption page, and the predictions page of ``predictions`` (a ``PredictionApp``) if given."""
    from .prediction_app import PAGE as PREDICTIONS_PAGE  # that module imports this one

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: dict, status: int = 200) -> None:
            self._send(status, json.dumps(value).encode("utf-8"), "application/json")

        def do_GET(self) -> None:  # noqa: N802 (the base class's name)
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/segment":
                self._json(app.segment())
            elif path == "/predictions":
                self._send(200, PREDICTIONS_PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/run":
                self._json(predictions.run() if predictions is not None else {"error": NO_RUN})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path not in ("/api/scene", "/api/predictions"):
                self._json({"error": "not found"}, 404)
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not isinstance(request, dict):
                    raise ValueError("the request must be a JSON object")
            except ValueError as exc:
                self._json({"error": f"bad request: {exc}"}, 400)
                return
            if path == "/api/scene":
                self._json(app.scene(request))
            else:
                self._json(predictions.predictions(request) if predictions is not None else {"error": NO_RUN})

        def log_message(self, *args: Any) -> None:  # requests are not logged
            pass

    return Handler


def serve(app: CorruptionApp, host: str = "127.0.0.1", port: int = 8765, *, predictions: Any = None) -> ThreadingHTTPServer:
    """The site's HTTP server, not yet running: call ``serve_forever()`` on it. Port 0 picks a free port."""
    return ThreadingHTTPServer((host, port), make_handler(app, predictions))
