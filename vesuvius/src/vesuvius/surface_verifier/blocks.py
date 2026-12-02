"""Blocks stored with the scan around them, and examples made from them without the network.

Reading the scan is the slow part of making an example; the rest (the
extension, the corruption, the augmentations, drawing the image) is geometry.
So what is stored is clean: a block of a segment (see
:func:`~.examples.draw_block`) and the level-0 voxels of the scan within
``reach`` voxels of it, as bricks of :data:`BRICK` voxels a side. One file per
block.

:class:`BlockDataset` makes examples from such a folder: any number per block,
each with its own extension, corruption and augmentations, with the image
drawn either way (``ExampleSettings.image``). The values are those the
segment's renderer reads from the scan (:class:`StoredScan` samples the same
voxels with ``vc_reader.resident.sample_array``). An example that would read
a voxel that is not stored is not made: another one is drawn.

A block whose surface lies where the scan holds nothing (voxels that are 0) is
not stored; a ``.skip`` file is left in its place.
"""

from __future__ import annotations

import itertools
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vc_reader.resident import sample_array

from .dataset import StreamDataset, _one_thread, collate_examples, item_of, name_of, seed_of
from .examples import Example, ExampleSettings, make_example
from .geometry import MeshPatch

BRICK = 32  # voxels a side
BLOCKS = "blocks.json"
OFFSETS = tuple(float(layer - 16) for layer in range(33))


class StoredScan:
    """Reads layers of the scan at points from the bricks stored with a block.

    It is a :class:`~.examples.PointRenderer`. ``missing`` is how many of the
    values of the last image were asked where no brick is stored; they are NaN.
    """

    def __init__(self, bricks: np.ndarray, index: np.ndarray, offsets: Sequence[float] = OFFSETS) -> None:
        index = np.asarray(index, dtype=np.int64)
        low = index.min(axis=0) * BRICK
        values = np.full(tuple((index.max(axis=0) + 1) * BRICK - low), np.nan, dtype=np.float32)
        for brick, (z, y, x) in zip(bricks, index * BRICK - low):
            values[z : z + BRICK, y : y + BRICK, x : x + BRICK] = brick
        self.values, self.low = values, low.astype(np.float32)
        self.offsets = np.asarray(offsets, dtype=np.float32)
        self.missing = 0

    def render_points(self, xyz: np.ndarray, normals: np.ndarray, *, step: float = 1.0) -> np.ndarray:
        """As :meth:`~.render.Renderer.render_points`: (layers, rows, cols) float32, NaN where ``xyz`` is not finite."""
        if step >= 2.0:
            raise ValueError(f"only level-0 voxels are stored; a step of {step} reads a coarser level")
        xyz = np.asarray(xyz, dtype=np.float32)
        valid = np.isfinite(xyz).all(axis=-1)
        points = np.where(valid[..., None], xyz, np.float32(0.0))
        along = np.where(valid[..., None], np.asarray(normals, dtype=np.float32), np.float32(0.0))
        at = (points[None] + self.offsets[:, None, None, None] * along[None])[..., ::-1] - self.low  # z, y, x in the box
        values = sample_array(self.values, np.ascontiguousarray(at, dtype=np.float32), order=1, boundary="constant", fill=float("nan"))
        self.missing = int((np.isnan(values) & valid[None]).sum())
        return np.where(valid[None], values, np.float32(np.nan))


def bricks_around(block: MeshPatch, reach: int, shape: Sequence[int]) -> np.ndarray:
    """The bricks (z, y, x numbers, one row each) of a scan of ``shape`` within ``reach`` voxels of the vertices of ``block``."""
    if not 0 < reach <= BRICK:
        raise ValueError(f"reach must be from 1 to {BRICK} voxels, got {reach}")
    points = block.xyz[block.valid][:, ::-1].astype(np.float64)
    found = [np.floor((points + shift) / BRICK).astype(np.int64) for shift in itertools.product((-reach, 0, reach), repeat=3)]
    index = np.unique(np.concatenate(found), axis=0)
    last = (np.asarray(shape, dtype=np.int64) - 1) // BRICK
    return index[((index >= 0) & (index <= last)).all(axis=1)]


def _file_of(folder: Path, place: int) -> Path:
    return folder / f"{place:07d}.npz"


def store_block(path: Path, block: MeshPatch, source: Any, *, reach: int = BRICK, max_empty: float = 0.1) -> bool:
    """Write ``block`` of the segment ``source`` and the scan around it to ``path``; False when it is skipped as empty.

    ``source`` gives ``scan_shape()``, ``voxels(low, high)`` and ``scroll`` (see
    :class:`~.dataset.SegmentSource`). The block is skipped, and ``path`` with
    the ending ``.skip`` written, when the voxel at more than ``max_empty`` of
    its vertices is 0 or outside the scan.
    """
    path = Path(path)
    shape = np.asarray(source.scan_shape(), dtype=np.int64)
    index = bricks_around(block, reach, shape)
    if len(index):
        low, high = index.min(axis=0) * BRICK, np.minimum((index.max(axis=0) + 1) * BRICK, shape)
        box = np.asarray(source.voxels(low.tolist(), high.tolist()))
        at = np.rint(block.xyz[block.valid][:, ::-1]).astype(np.int64) - low
        inside = ((at >= 0) & (at < box.shape)).all(axis=1)
        empty = 1.0 - float((box[tuple(at[inside].T)] != 0).sum()) / max(len(at), 1)
    else:
        empty = 1.0
    if empty > max_empty:
        path.with_suffix(".skip").write_text(f"{empty:.4f}\n")
        return False
    bricks = np.zeros((len(index), BRICK, BRICK, BRICK), dtype=box.dtype)  # a brick at the end of the scan is filled up with 0
    for brick, (z, y, x) in zip(bricks, index * BRICK - low):
        part = box[z : z + BRICK, y : y + BRICK, x : x + BRICK]
        brick[: part.shape[0], : part.shape[1], : part.shape[2]] = part
    partial = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(
        partial, xyz=block.xyz, valid=block.valid, scale=np.asarray(block.scale), origin=np.asarray(block.origin), source=np.asarray(block.source),
        segment=np.asarray(name_of(source)), scroll=np.asarray(source.scroll), bricks=bricks, index=index.astype(np.int32),
        reach=np.asarray(reach), empty=np.asarray(empty),
    )
    os.replace(partial, path)
    return True


def read_block(path: Path, offsets: Sequence[float] = OFFSETS) -> tuple[MeshPatch, StoredScan, str]:
    """The block of ``path``, what reads the scan stored with it at the layer ``offsets``, and its scroll."""
    with np.load(path) as stored:
        block = MeshPatch(stored["xyz"], stored["valid"], tuple(stored["scale"].tolist()), tuple(stored["origin"].tolist()), str(stored["source"]))
        return block, StoredScan(stored["bricks"], stored["index"], offsets), str(stored["scroll"])


def _listed(folder: Path, ending: str) -> list[int]:
    return sorted(int(entry.name[: -len(ending)]) for entry in os.scandir(folder) if entry.name.endswith(ending) and entry.name[: -len(ending)].isdigit())


class _Storing(Dataset):
    """Draws and stores the blocks of a folder that are neither stored nor skipped yet; an item is (place, stored or not)."""

    def __init__(self, dataset: StreamDataset, folder: Path, length: int, reach: int, max_empty: float) -> None:
        self.dataset, self.folder, self.reach, self.max_empty = dataset, folder, reach, max_empty
        done = set(_listed(folder, ".npz")) | set(_listed(folder, ".skip"))
        self.missing = [place for place in range(length) if place not in done]

    def __len__(self) -> int:
        return len(self.missing)

    def __getitem__(self, at: int) -> tuple[int, bool]:
        place = self.missing[at]
        which, block = self.dataset.block(place)
        return place, store_block(_file_of(self.folder, place), block, self.dataset.sources[which], reach=self.reach, max_empty=self.max_empty)


def store_blocks(dataset: StreamDataset, folder: str | os.PathLike[str], *, length: int, num_workers: int = 0, threads: int = 0,
                 reach: int = BRICK, max_empty: float = 0.1, log: Callable[[str], None] | None = None) -> tuple[int, int]:
    """Store blocks ``0`` to ``length - 1`` of ``dataset`` in ``folder``; how many were stored and how many skipped now.

    Block ``place`` is ``dataset.block(place)``: it depends on the dataset's
    seed, balance and segments, and on ``place``. Blocks already stored or
    skipped are kept, so a run that stopped goes on where it was, and a folder
    is made longer by a larger ``length``. Its sources must give the scan (see
    :func:`store_block`). Reading the scan is what takes the time, and it
    can be done for several blocks at once in two ways. With ``threads``, this
    process draws the blocks, so every segment is in memory once, and that many
    threads read the scan and write the files: the way for segments that are
    large. With ``num_workers`` instead, that many processes each draw and
    store their own blocks, and each holds the segments it opens.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    described = {"seed": dataset.seed, "balance": dataset.balance, "segments": [name_of(source) for source in dataset.sources],
                 "scrolls": sorted({source.scroll for source in dataset.sources}), "brick": BRICK, "reach": int(reach), "max_empty": float(max_empty)}
    about = folder / BLOCKS
    if about.exists() and json.loads(about.read_text()) != described:
        raise ValueError(f"{folder} holds the blocks of another dataset: see {about}")
    about.write_text(json.dumps(described, indent=1))
    storing = _Storing(dataset, folder, int(length), int(reach), float(max_empty))
    options = {"worker_init_fn": _one_thread} if num_workers > 0 else {}
    stored = skipped = 0

    def in_threads():
        with ThreadPoolExecutor(threads) as pool:
            waiting: deque = deque()
            for place in storing.missing:
                which, block = dataset.block(place)
                waiting.append((place, pool.submit(store_block, _file_of(folder, place), block, dataset.sources[which], reach=reach, max_empty=max_empty)))
                if len(waiting) >= 2 * threads:  # blocks are not drawn far ahead of the threads
                    first, future = waiting.popleft()
                    yield first, future.result()
            for first, future in waiting:
                yield first, future.result()

    results = in_threads() if threads > 0 else DataLoader(storing, batch_size=None, num_workers=num_workers, **options)
    for done, (place, kept) in enumerate(results, start=1):
        stored, skipped = stored + bool(kept), skipped + (not kept)
        if log is not None and (done % 20 == 0 or done == len(storing)):
            log(f"{folder.name}: {done} of {len(storing)} blocks done ({stored} stored, {skipped} skipped as empty; block {int(place)})")
    return stored, skipped


class BlockDataset(Dataset):
    """Examples made from the blocks stored in ``folder`` (see :func:`store_blocks`), with the layout of :class:`~.dataset.ExampleDataset`.

    Example ``index`` depends on ``seed``, ``reuse``, the blocks of the folder
    and ``index`` only, and there is one for every ``index >= 0``; ``length``
    is what a pass of a loader takes (:class:`~.dataset.Onward` gives the
    indices of pass after pass). ``reuse`` examples that follow each other are
    of one block, so a process reads a block's file once for them; the blocks
    come in a new order each time all have been used. ``blocks`` takes only
    the first stored blocks of the folder. ``offsets`` are the layers, in
    voxels along the normal. An example that would read voxels that are not
    stored is drawn again, up to ``attempts`` times, then made from another
    block.
    """

    def __init__(self, folder: str | os.PathLike[str], settings: ExampleSettings = ExampleSettings(), *, length: int, seed: int = 0,
                 reuse: int = 8, offsets: Sequence[float] = OFFSETS, attempts: int = 8, blocks: int | None = None) -> None:
        self.folder = Path(folder)
        self.described = json.loads((self.folder / BLOCKS).read_text())
        self.places = _listed(self.folder, ".npz")[:blocks]
        if not self.places:
            raise ValueError(f"{self.folder} holds no block")
        if length < 1 or reuse < 1:
            raise ValueError(f"length and reuse must be at least 1, got {length} and {reuse}")
        self.settings, self.length, self.seed, self.reuse = settings, int(length), int(seed), int(reuse)
        self.offsets, self.attempts = tuple(float(value) for value in offsets), int(attempts)
        self._order: tuple[int, list[int]] | None = None
        self._read: tuple[int, tuple[MeshPatch, StoredScan, str]] | None = None

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_read"] = None  # a block held in memory belongs to one process
        return state

    def __len__(self) -> int:
        return self.length

    def about(self) -> dict[str, Any]:
        """What decides the examples, as :func:`~.dataset.store_examples` writes it next to them."""
        return {
            "image": self.settings.image, "seed": self.seed, "balance": self.described["balance"], "segments": self.described["segments"],
            "scrolls": self.described["scrolls"], "offsets": list(self.offsets), "blocks": len(self.places), "reuse": self.reuse,
        }

    def place_of(self, index: int) -> int:
        """The block that example ``index`` is made from."""
        turn, at = divmod(index // self.reuse, len(self.places))
        if self._order is None or self._order[0] != turn:
            generator = torch.Generator().manual_seed(seed_of(self.seed, -1 - turn))
            self._order = (turn, torch.randperm(len(self.places), generator=generator).tolist())
        return self.places[self._order[1][at]]

    def _block(self, place: int) -> tuple[MeshPatch, StoredScan, str]:
        if self._read is None or self._read[0] != place:
            self._read = None  # the last block is let go before the next one is read: each holds a box of voxels
            self._read = (place, read_block(_file_of(self.folder, place), self.offsets))
        return self._read[1]

    def example(self, index: int) -> tuple[Example, str]:
        """Example ``index`` whole, with the sample it was made from, and the scroll it shows."""
        if index < 0:
            raise IndexError(f"example {index}")
        for hop in range(4):  # another block, should no example be made of this one or none fit the stored scan
            block, scan, scroll = self._block(self.place_of(index + hop * self.reuse * len(self.places)))
            for attempt in range(self.attempts):
                generator = torch.Generator().manual_seed(seed_of(seed_of(self.seed, index), attempt + hop * self.attempts))
                try:
                    example = make_example([block], [scan], generator, self.settings, blocks=lambda number: (0, block))
                except RuntimeError:
                    # Every attempt of make_example failed: a place of which nearly no window can be used (seen: a surface that
                    # cannot be laid flat). More rounds on it cost minutes for the examples of one block; another block is read.
                    break
                if scan.missing == 0:
                    return example, scroll
        raise RuntimeError(f"no example of index {index} fits the scan stored with its blocks")

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index)
        example, scroll = self.example(index)
        return item_of(index, example, scroll)


class _Chunks(torch.utils.data.Sampler):
    """The indices of pass after pass (as :class:`~.dataset.Onward`), in lists that each hold examples of one block."""

    def __init__(self, length: int, reuse: int) -> None:
        self.length, self.reuse, self.next = int(length), int(reuse), 0

    def __len__(self) -> int:
        return math.ceil(self.length / self.reuse)

    def __iter__(self):
        at, self.next = self.next, self.next + self.length
        end = at + self.length
        while at < end:
            stop = min((at // self.reuse + 1) * self.reuse, end)
            yield list(range(at, stop))
            at = stop


class BlockLoader:
    """The training batches of a :class:`BlockDataset`, pass after pass.

    Reading the file of a block is what takes the time, so a worker process
    makes the ``reuse`` examples of one block in a row and the file is read
    once for all of them. ``mixed`` examples wait in this process and every
    batch is drawn from them at random, so that a batch shows several blocks.
    A pass gives each of its ``len(dataset)`` examples once, in batches of
    ``batch_size``; the next pass goes on with new examples. The batches depend
    on the dataset, ``mixed``, ``seed`` and the number of the pass only.
    ``mixed`` examples are held in memory, and one more block of them per
    worker process.
    """

    def __init__(self, dataset: BlockDataset, batch_size: int, *, num_workers: int = 0, mixed: int = 128, seed: int = 0) -> None:
        if batch_size < 1 or mixed < 0:
            raise ValueError(f"batch_size must be at least 1 and mixed at least 0, got {batch_size} and {mixed}")
        self.dataset, self.batch_size, self.mixed, self.seed, self.passes = dataset, int(batch_size), int(mixed), int(seed), 0
        options: dict[str, Any] = {"worker_init_fn": _one_thread, "persistent_workers": True, "prefetch_factor": 1} if num_workers > 0 else {}
        self._loader = DataLoader(dataset, batch_sampler=_Chunks(len(dataset), dataset.reuse), num_workers=num_workers, collate_fn=list, **options)

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.batch_size)

    def skip(self, passes: int) -> None:
        """Go on with the pass that follows ``passes`` passes, as if they had been given: for a run that goes on after it was stopped."""
        self.passes = int(passes)
        self._loader.batch_sampler.next = self.passes * len(self.dataset)

    def __iter__(self):
        generator = torch.Generator().manual_seed(seed_of(self.seed, self.passes))
        self.passes += 1
        waiting: list[dict[str, Any]] = []

        def drawn(count: int) -> dict[str, Any]:
            items = []
            for _ in range(count):
                at = int(torch.randint(len(waiting), (1,), generator=generator))
                waiting[at], waiting[-1] = waiting[-1], waiting[at]
                items.append(waiting.pop())
            return collate_examples(items)

        for items in self._loader:
            waiting.extend(items)
            while len(waiting) >= max(self.mixed, self.batch_size):
                yield drawn(self.batch_size)
        while waiting:
            yield drawn(min(self.batch_size, len(waiting)))


def evaluation_reuse(folder: str | os.PathLike[str], length: int) -> int:
    """Examples per block so that ``length`` examples use every block of ``folder`` about once."""
    return max(1, math.ceil(length / max(len(_listed(Path(folder), ".npz")), 1)))
