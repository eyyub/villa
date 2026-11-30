"""Training examples as a torch dataset.

:class:`ExampleDataset` makes examples on the fly with :func:`~.examples.make_example`.
Example ``index`` is made from a random generator seeded by the dataset's seed
and that index alone, so a dataset gives the same examples whatever the number
of worker processes, the batch size or the order in which they are asked for.

A batch from :func:`example_loader` is a dict:

* ``image``: (batch, layers, rows, cols) float32, the slab: the CT values as
  they are stored, and the settings' ``fill`` where ``known`` is False. The
  layers are the channels of a 2D convolution; ``image[:, None]`` is the
  (batch, 1, layers, rows, cols) a 3D convolution takes.
* ``known``, ``candidate``, ``wrong``: (batch, rows, cols) bool, per pixel: it
  has a 3D point, it shows a candidate, it shows a wrong candidate.
* ``cell``: (batch, rows, cols) int64, the number of the grid cell a pixel lies
  in, -1 without a point; the pixels of one candidate share a number.
* ``cell_known``, ``cell_candidate``, ``cell_wrong``: (batch, cells rows, cells
  cols) bool, the same masks with one element per grid cell shown. Only for
  images drawn on the grid (``image="cells"``).
* ``corrupted``: (batch,) bool, the example has a wrong candidate.
* ``index``: (batch,) int64; ``origin``: (batch, 2) int64, the first vertex
  (row, col) of the block in its segment; ``grid``: (batch, 2) int64, the rows
  and columns of cells of the block, so that cell number ``n`` is cell
  ``(n // cols, n % cols)`` of the block; ``segment``, ``scroll`` and
  ``recipe``: lists, the names of the segment and of its scroll, and the steps
  that made the example with the values drawn.

Segments are opened in the process that reads them (each worker opens its own),
from a :class:`SegmentSource`, and only when an example is first drawn from
them. A dataset can hold segments of several scrolls: :func:`catalog_sources`
lists them from the catalog, :func:`hold_out` sets one scroll aside to
evaluate on, and ``balance`` says how often each segment is drawn.

Reading the CT is what takes the time when its chunks are not on a local
disk, and two things avoid reading it again and again. :class:`StreamDataset`
gives examples without end and makes many of them, each with its own
corruption, from every block it reads, so a small chunk cache is enough for
training. :func:`store_examples` writes the examples of a dataset to a folder
once, one file each, and :class:`StoredDataset` gives them back with the same
batch layout, without the CT or the surface: this is for sets that must be the
same every time, like the evaluation sets. This module needs torch (the
``models`` extra).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

import torch
from torch.utils.data import DataLoader, Dataset

from vc_reader import tifxyz

from .data import SegmentRef, _catalog, find_segment, list_segments, localize, open_segment, open_volume
from .examples import Example, ExampleSettings, PointRenderer, block_half, draw_block, example_of, make_example
from .sample import draw_sample
from .geometry import MeshPatch, patch_from_surface
from .render import Renderer, RenderSettings

STACKED = ("image", "known", "candidate", "wrong", "cell", "cell_known", "cell_candidate", "cell_wrong")
LISTED = ("segment", "scroll", "recipe")


BALANCES = ("scroll", "points")


class Source(Protocol):
    """Where one segment comes from. It is sent to worker processes, so it must pickle.

    ``scroll`` names the scroll the segment is of. ``weight()`` is its number
    of vertices, found without keeping the segment open.
    """

    scroll: str

    def open(self) -> tuple[MeshPatch, PointRenderer]: ...

    def weight(self) -> float: ...


# The CT pyramids opened in this process: the segments of one scroll share one, and its caches.
_VOLUMES: dict[tuple, Any] = {}
_VOLUMES_LOCK = threading.Lock()


def name_of(source: Any) -> str:
    """The name of a source's segment: that of its catalog entry, or its own ``name``."""
    return getattr(getattr(source, "ref", None), "name", "") or getattr(source, "name", "")


@dataclass(frozen=True)
class SegmentSource:
    """A segment of the catalog (or of local paths), read with one layer per offset along the normal.

    ``offsets`` are in voxels; ``(0.0,)`` is the layer on the sheet alone. The
    other fields are those of :func:`~.data.open_segment`; ``memory_cache_bytes``
    is per process and per scroll. ``cache_max_bytes`` caps the disk cache
    ``cache_dir``: without it the cache grows with every place read.
    """

    ref: SegmentRef
    offsets: tuple[float, ...] = (0.0,)
    data_root: str | None = None
    cache_dir: str | None = None
    cache_max_bytes: int | None = None
    offline: bool = False
    memory_cache_bytes: int = 512 << 20
    threads: int | None = None

    @property
    def scroll(self) -> str:
        return self.ref.scroll_id or self.ref.volume_location

    def weight(self) -> float:
        options = {} if self.cache_dir is None else {"cache_dir": os.fspath(self.cache_dir)}
        return float(tifxyz.read(localize(self.ref.surface_location, self.data_root), **options).valid.sum())

    def _options(self) -> tuple[dict[str, Any], tuple]:
        options = dict(
            data_root=self.data_root, cache_dir=self.cache_dir, cache_max_bytes=self.cache_max_bytes, offline=self.offline,
            memory_cache_bytes=self.memory_cache_bytes, threads=self.threads,
        )
        return options, (os.getpid(), localize(self.ref.volume_location, self.data_root), *sorted(options.items(), key=lambda item: item[0]))

    def open(self) -> tuple[MeshPatch, PointRenderer]:
        segment = open_segment(self.ref, volume=self._volume(), **self._options()[0])
        patch = patch_from_surface(segment.surface, source=segment.ref.name)
        return patch, Renderer(segment.volume, RenderSettings(offsets=tuple(self.offsets)))

    def _volume(self) -> Any:
        options, key = self._options()
        with _VOLUMES_LOCK:  # threads of a process open a scroll's pyramid once
            if key not in _VOLUMES:
                _VOLUMES[key] = open_volume(self.ref, **options)
            return _VOLUMES[key]

    def renderer(self) -> PointRenderer:
        """What reads the CT of this segment, without reading its surface."""
        return Renderer(self._volume(), RenderSettings(offsets=tuple(self.offsets)))

    def scan_shape(self) -> tuple[int, int, int]:
        """The size of the scan in level-0 voxels (z, y, x)."""
        return tuple(int(size) for size in self._volume().level(0).shape)

    def voxels(self, low: Sequence[int], high: Sequence[int]) -> np.ndarray:
        """The level-0 voxels of the scan from ``low`` to ``high`` (z, y, x; ``high`` is left out), which must lie in the scan."""
        return np.asarray(self._volume().level(0)[low[0] : high[0], low[1] : high[1], low[2] : high[2]])


def seed_of(seed: int, index: int) -> int:
    """The seed of example ``index`` of a dataset with ``seed``: a fixed mix of the two."""
    digest = hashlib.blake2b(f"{int(seed)}:{int(index)}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 1


def catalog_sources(
    scrolls: Sequence[str] | Mapping[str, Sequence[str] | None],
    *,
    per_scroll: int | None = None,
    catalog=None,
    **options: Any,
) -> list[SegmentSource]:
    """Sources for segments of the catalog's ``scrolls``.

    ``scrolls`` is scroll ids, or a mapping from a scroll id to the segment ids
    to take of it (``None``: those registered to a CT volume, in id order, the
    first ``per_scroll`` of them if given). Each segment is read on the first
    volume, in id order, that it is registered to. ``options`` are the other
    fields of :class:`SegmentSource`.
    """
    if not isinstance(scrolls, Mapping):
        scrolls = {scroll: None for scroll in scrolls}
    if catalog is None:
        catalog = _catalog()  # read once for all the scrolls
    sources = []
    for scroll, segments in scrolls.items():
        if segments is None:
            segments = sorted(row["segment_id"] for row in list_segments(scroll, catalog=catalog) if row["volume_ids"])
            segments = segments[:per_scroll]
        if not segments:
            raise LookupError(f"{scroll} has no segment registered to a CT volume")
        sources += [SegmentSource(find_segment(scroll, segment, catalog=catalog), **options) for segment in segments]
    return sources


def hold_out(sources: Sequence[Source], scroll: str) -> tuple[list[Source], list[Source]]:
    """``sources`` without those of ``scroll``, and those of ``scroll``: what to train on and what to keep unseen."""
    seen = [source for source in sources if source.scroll != scroll]
    unseen = [source for source in sources if source.scroll == scroll]
    if not seen or not unseen:
        raise ValueError(f"holding out {scroll!r} leaves {len(seen)} segments to train on and {len(unseen)} held out")
    return seen, unseen


class _Opened:
    """The segments of a dataset in one process, each opened when first asked for; the least recently used are dropped."""

    def __init__(self, sources: Sequence[Source], keep: int) -> None:
        self.sources, self.keep = sources, keep
        self.items: OrderedDict[int, tuple[MeshPatch, PointRenderer]] = OrderedDict()
        self.alone: dict[int, PointRenderer] = {}  # renderers made without their surface
        self.scroll_of: dict[str, str] = {}  # by the name of a segment's patch
        self.patches, self.renderers = _Part(self, 0), _Part(self, 1)

    def get(self, which: int) -> tuple[MeshPatch, PointRenderer]:
        if which not in self.items:
            self.items[which] = self.sources[which].open()
            self.scroll_of[self.items[which][0].source] = self.sources[which].scroll
            while len(self.items) > self.keep:
                self.items.popitem(last=False)
        self.items.move_to_end(which)
        return self.items[which]


class _Part:
    """The patches, or the renderers, of :class:`_Opened`, as the sequence :func:`make_example` takes."""

    def __init__(self, opened: _Opened, part: int) -> None:
        self.opened, self.part = opened, part

    def __len__(self) -> int:
        return len(self.opened.sources)

    def __getitem__(self, which: int):
        if self.part == 1:  # a renderer needs no surface, if the source can give it alone
            source = self.opened.sources[which]
            if hasattr(source, "renderer"):
                if which not in self.opened.alone:
                    self.opened.alone[which] = source.renderer()
                return self.opened.alone[which]
        return self.opened.get(which)[self.part]


class ExampleDataset(Dataset):
    """``length`` examples of ``sources`` made with ``settings``; example ``index`` depends on ``seed`` and ``index`` only.

    ``balance`` says which segment an example is drawn from. ``"scroll"``: every
    scroll is equally likely, and within a scroll a segment in proportion to
    its number of vertices. ``"points"``: a segment in proportion to its number
    of vertices whatever its scroll, so a scroll with more traced surface gives
    more examples. ``opened`` is how many segments a process keeps open.
    ``points`` is the number of vertices of each source when it is already
    known (:meth:`points_of` gives it); without it every surface is read once
    to count them.
    An example that fails (a read from the network, say) is made again up to
    ``retries`` times before the error is raised.
    """

    retries = 2

    def __init__(
        self,
        sources: Sequence[Source],
        settings: ExampleSettings = ExampleSettings(),
        *,
        length: int,
        seed: int = 0,
        balance: str = "scroll",
        opened: int = 16,
        points: Sequence[float] | None = None,
    ) -> None:
        if not sources:
            raise ValueError("at least one segment is needed")
        if length < 1:
            raise ValueError(f"length must be at least 1, got {length}")
        if balance not in BALANCES:
            raise ValueError(f"balance must be one of {BALANCES}, got {balance!r}")
        self.sources = tuple(sources)
        self.settings = settings
        self.length = int(length)
        self.seed = int(seed)
        self.balance = balance
        self.opened = int(opened)
        if points is not None and len(points) != len(self.sources):
            raise ValueError(f"{len(points)} numbers of vertices for {len(self.sources)} segments")
        self.points = None if points is None else tuple(float(value) for value in points)
        self._weights: torch.Tensor | None = None
        self._opened: tuple[int, _Opened] | None = None

    def weights(self) -> torch.Tensor:
        """How likely each source is to be drawn for an example (they sum to 1). Found once: it reads every surface."""
        if self._weights is None:
            weights = torch.tensor(self.points_of(), dtype=torch.float64)
            if self.balance == "scroll":
                scrolls = [source.scroll for source in self.sources]
                for scroll in set(scrolls):
                    of_scroll = torch.tensor([name == scroll for name in scrolls])
                    weights[of_scroll] /= weights[of_scroll].sum()
            self._weights = weights / weights.sum()
        return self._weights

    def points_of(self) -> tuple[float, ...]:
        """The number of vertices of each source."""
        if self.points is None:
            self.points = tuple(float(source.weight()) for source in self.sources)
        return self.points

    def __getstate__(self) -> dict:
        self.weights()  # found here once, not in every worker process
        state = dict(self.__dict__)
        state["_opened"] = None  # what is opened belongs to one process
        return state

    def about(self) -> dict[str, Any]:
        """What decides the examples, as :func:`store_examples` writes it next to them."""
        return {
            "image": self.settings.image, "seed": self.seed, "balance": self.balance,
            "segments": [name_of(source) for source in self.sources], "points": list(self.points_of()),
            "scrolls": sorted({source.scroll for source in self.sources}),
            "offsets": list(getattr(self.sources[0], "offsets", ())),
        }

    def __len__(self) -> int:
        return self.length

    def _open(self) -> _Opened:
        if self._opened is None or self._opened[0] != os.getpid():  # also after a fork
            self._opened = (os.getpid(), _Opened(self.sources, self.opened))
        return self._opened[1]

    def example(self, index: int) -> Example:
        """Example ``index`` whole, with the sample it was made from."""
        if not 0 <= index < self.length:
            raise IndexError(f"example {index} of a dataset of {self.length}")
        return self._make(index)

    def _make(self, index: int, blocks: Callable[[int], tuple[int, MeshPatch]] | None = None) -> Example:
        opened = self._open()
        generator = torch.Generator().manual_seed(seed_of(self.seed, index))
        return make_example(opened.patches, opened.renderers, generator, self.settings, weights=self.weights(), blocks=blocks)

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index)
        for failures in range(self.retries + 1):
            try:
                return self.item_of(index, self.example(index))
            except IndexError:
                raise
            except Exception:  # an example depends on its index only, so making it again gives the same one
                if failures == self.retries:
                    raise
                time.sleep(5.0 * (failures + 1))
        raise AssertionError("unreachable")

    def item_of(self, index: int, example: Example) -> dict[str, Any]:
        """What a batch holds of ``example``, which is example ``index`` of this dataset."""
        return item_of(index, example, self._open().scroll_of[example.sample.source])


def item_of(index: int, example: Example, scroll: str) -> dict[str, Any]:
    """What a batch holds of ``example``, which is example ``index`` of a dataset and shows a segment of ``scroll``."""
    item = {name: getattr(example, name) for name in STACKED if getattr(example, name) is not None}
    item["corrupted"] = example.wrong.any()
    item["index"] = torch.tensor(index)
    item["origin"] = torch.tensor(example.sample.origin)
    item["grid"] = torch.tensor(example.sample.wrong.shape)
    item["segment"] = example.sample.source
    item["scroll"] = scroll
    item["recipe"] = example.sample.recipe
    return item


class StreamDataset(ExampleDataset):
    """Examples without end, made so that the CT read for one example serves many.

    ``places`` blocks are in use at a time. Example ``index`` is made from block
    ``index % places`` of them, with its own extension, corruption and
    augmentations, and each of the blocks is replaced by a newly drawn one
    after ``reuse`` examples, one block after the other and not all together.
    So ``length`` examples read about ``length / reuse`` new blocks from the
    CT, and a chunk cache that holds ``places`` blocks serves the rest.

    Example ``index`` depends on ``seed``, ``places``, ``reuse`` and ``index``
    only, and there is one for every ``index >= 0``: ``length`` is only what a
    pass of a loader takes. :class:`Onward` gives the indices of pass after
    pass, so that no example comes twice.

    Drawing a block needs its whole segment in memory; making an example of it
    does not. With ``blocks_dir``, a folder that the processes of a loader
    share, the first process that draws a block writes it there (a few
    kilobytes) and the others read it, so a process opens few segments however
    many the dataset has. Files of blocks no longer in use are removed.

    With ``ahead``, making example ``index`` also starts reading, in
    ``threads`` background threads of the process, the blocks that the next
    ``ahead`` examples need and their CT, so the examples that follow find
    them in the reader's caches. It changes no example. One process can then
    feed training from a remote scan: the downloads run beside it.
    """

    def __init__(self, sources: Sequence[Source], settings: ExampleSettings = ExampleSettings(), *, length: int,
                 places: int = 512, reuse: int = 32, blocks_dir: str | os.PathLike[str] | None = None,
                 ahead: int = 0, threads: int = 8, **options: Any) -> None:
        super().__init__(sources, settings, length=length, **options)
        if places < 1 or reuse < 1:
            raise ValueError(f"places and reuse must be at least 1, got {places} and {reuse}")
        self.places, self.reuse = int(places), int(reuse)
        self.blocks_dir = None if blocks_dir is None else Path(blocks_dir)
        self.ahead, self.threads = int(ahead), int(threads)
        self._blocks: OrderedDict[tuple[int, int], tuple[int, MeshPatch]] = OrderedDict()
        self._reading: tuple[int, ThreadPoolExecutor, OrderedDict[int, Future], threading.RLock] | None = None

    def about(self) -> dict[str, Any]:
        return {**super().about(), "places": self.places, "reuse": self.reuse}  # what decides which block an example shows

    def place_of(self, index: int) -> int:
        """The number of the block that example ``index`` is made from; examples with one number share their block."""
        which, turn = index % self.places, index // self.places
        return which + self.places * ((turn + which * self.reuse // self.places) // self.reuse)

    def example(self, index: int) -> Example:
        if index < 0:
            raise IndexError(f"example {index}")
        place = self.place_of(index)
        if self.ahead > 0:
            _, pool, asked, _ = self._threads()
            for later in range(index, index + 1 + self.ahead):
                number = self.place_of(later)
                if number not in asked:
                    asked[number] = pool.submit(self._read, number)
            while len(asked) > 4 * self.places:
                asked.popitem(last=False)
            asked[place].result()  # its block is being read: wait for that, not beside it
        return self._make(index, lambda number: self.block(place, number))

    def _threads(self) -> tuple[int, ThreadPoolExecutor, OrderedDict[int, Future], threading.RLock]:
        if self._reading is None or self._reading[0] != os.getpid():
            self._reading = (os.getpid(), ThreadPoolExecutor(max(1, self.threads)), OrderedDict(), threading.RLock())
        return self._reading

    def _read(self, place: int) -> None:
        """Draw the first block of ``place`` and read the CT one example of it needs. What fails here fails again, and is reported, in the example."""
        try:
            which, block = self.block(place)
            with self._threads()[3]:
                renderer = self._open().renderers[which]
            generator = torch.Generator().manual_seed(seed_of(self.seed, -1 - place))
            example_of(draw_sample(block, generator, **self.settings.extension), renderer, self.settings)
        except Exception:
            pass

    def _file(self, place: int, number: int) -> Path:
        return self.blocks_dir / f"{self.seed}-{place}-{number}.npz"

    def block(self, place: int, number: int = 0) -> tuple[int, MeshPatch]:
        """Block ``number`` of the place numbered ``place``, with the number of its segment; it depends on those and ``seed`` only."""
        found = self._blocks.get((place, number))  # a block already drawn is not waited for behind the drawing of another
        if found is None:
            with self._threads()[3]:  # one thread at a time draws blocks: it opens segments
                found = self._block(place, number)
        self._open().scroll_of[found[1].source] = self.sources[found[0]].scroll
        return found

    def _block(self, place: int, number: int) -> tuple[int, MeshPatch]:
        key = (place, number)
        opened = self._open()
        if key in self._blocks:  # drawn by another thread while this one waited
            return self._blocks[key]
        found = None
        if self.blocks_dir is not None and self._file(place, number).exists():
            with np.load(self._file(place, number)) as stored:
                found = int(stored["which"]), MeshPatch(
                    xyz=stored["xyz"], valid=stored["valid"], scale=tuple(float(value) for value in stored["scale"]),
                    origin=tuple(int(value) for value in stored["origin"]), source=str(stored["source"]))
        if found is None:
            generator = torch.Generator().manual_seed(seed_of(seed_of(self.seed, -1 - place), number))  # not the seed of any example
            for _ in range(self.settings.attempts):
                which = int(torch.multinomial(self.weights(), 1, generator=generator))
                patch = opened.patches[which]
                try:
                    found = which, draw_block(patch, generator, half=block_half(self.settings, 1.0 / patch.scale[0]))
                    break
                except ValueError:  # this segment cannot hold a block
                    continue
            else:
                raise RuntimeError(f"no block could be drawn in {self.settings.attempts} attempts")
            if self.blocks_dir is not None:
                self.blocks_dir.mkdir(parents=True, exist_ok=True)
                partial = self._file(place, number).with_suffix(f".{os.getpid()}.partial")
                with open(partial, "wb") as file:
                    np.savez(file, which=found[0], xyz=found[1].xyz, valid=found[1].valid, scale=np.array(found[1].scale),
                             origin=np.array(found[1].origin), source=np.array(found[1].source))
                os.replace(partial, self._file(place, number))  # two processes that draw it write the same block
                for old in range(4):  # the block this place of the list held three turns ago is no longer in use
                    self._file(place - 3 * self.places, old).unlink(missing_ok=True)
        self._blocks[key] = found
        while len(self._blocks) > 4 * self.places:  # the oldest drawn: a block is in use while about ``places`` others are drawn
            self._blocks.popitem(last=False)
        return found

    def __getstate__(self) -> dict:
        return {**super().__getstate__(), "_blocks": OrderedDict(), "_reading": None}


class Onward(torch.utils.data.Sampler):
    """The indices ``0 .. length - 1`` on the first pass, the next ``length`` on the second, and so on."""

    def __init__(self, length: int, first: int = 0) -> None:
        self.length, self.next = int(length), int(first)

    def __len__(self) -> int:
        return self.length

    def __iter__(self):
        first, self.next = self.next, self.next + self.length
        return iter(range(first, first + self.length))


def collate_examples(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """A batch of examples: tensors stacked along a new first dimension, names and recipes as lists."""
    return {name: [item[name] for item in items] if name in LISTED else torch.stack([item[name] for item in items]) for name in items[0]}


def _one_thread(_: int) -> None:
    torch.set_num_threads(1)  # a worker makes one example at a time; more threads only compete


def example_loader(dataset: Dataset, batch_size: int, *, num_workers: int = 0, **options: Any) -> DataLoader:
    """A ``DataLoader`` of ``dataset`` (made on the fly or stored) giving batches as described in the module.

    ``options`` go to the ``DataLoader``.
    """
    if num_workers > 0:
        options.setdefault("worker_init_fn", _one_thread)
        options.setdefault("persistent_workers", True)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_examples, **options)


STORED = "stored.json"  # in a folder of stored examples: what they are
_INTEGERS = {"uint8": (0, 255), "uint16": (0, 65535)}


def _file_of(folder: Path, index: int) -> Path:
    return folder / f"{index:07d}.npz"


def _missing(folder: Path, length: int) -> list[int]:
    """The examples below ``length`` that have no file in ``folder``, from one listing of the folder."""
    present = {entry.name for entry in os.scandir(folder)}
    return [index for index in range(length) if _file_of(folder, index).name not in present]


def _write_item(path: Path, item: Mapping[str, Any], dtype: str) -> None:
    arrays: dict[str, np.ndarray] = {}
    for name, value in item.items():
        if name == "image":
            image = value.numpy()
            if dtype in _INTEGERS:
                low, high = _INTEGERS[dtype]
                if image.min() < low - 0.5 or image.max() > high + 0.5:
                    raise ValueError(f"values from {image.min():g} to {image.max():g} cannot be stored as {dtype}")
                image = np.rint(image).clip(low, high)
            arrays[name] = image.astype(dtype)
        elif name == "cell":
            arrays[name] = value.numpy().astype(np.int16 if int(value.max()) < 2**15 else np.int32)
        elif name == "recipe":
            arrays[name] = np.array(json.dumps([[step, values] for step, values in value], default=str))
        elif isinstance(value, torch.Tensor):
            arrays[name] = value.numpy()
        else:
            arrays[name] = np.array(value)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as file:
        np.savez_compressed(file, **arrays)
    os.replace(partial, path)  # a file with the final name is whole


class _Storing(Dataset):
    """Makes and writes the examples of a dataset that have no file yet; an item is the index written."""

    def __init__(self, dataset: Dataset, folder: Path, dtype: str) -> None:
        self.dataset, self.folder, self.dtype = dataset, folder, dtype
        self.missing = _missing(folder, len(dataset))

    def __len__(self) -> int:
        return len(self.missing)

    def __getitem__(self, place: int) -> int:
        index = self.missing[place]
        _write_item(_file_of(self.folder, index), self.dataset[index], self.dtype)
        return index


def store_examples(
    dataset: ExampleDataset,
    folder: str | os.PathLike[str],
    *,
    num_workers: int = 0,
    dtype: str = "uint8",
    log: Callable[[str], None] | None = None,
) -> int:
    """Write every example of ``dataset`` to ``folder``, one file each, and return how many were written now.

    ``dataset`` is any dataset of examples with an ``about()``: what decides
    its examples, which is written next to them.

    Examples that already have a file are kept, so a run that stopped goes on
    where it was, and a folder can be made longer by storing the same dataset
    with a larger length. The examples of a :class:`StreamDataset` are written
    in their order, so store one with ``places=1``: then the ``reuse`` examples
    of a block follow each other while its chunks are in memory. ``dtype`` is how the slab is stored: with ``"uint8"`` (or
    ``"uint16"``) every value is rounded to the nearest whole level, at most
    0.5 away, which takes a quarter (or half) of the room of ``"float32"``;
    ``"float32"`` stores the values as they are. :class:`StoredDataset` reads
    the folder.
    """
    if dtype not in (*_INTEGERS, "float16", "float32"):
        raise ValueError(f"dtype must be uint8, uint16, float16 or float32, got {dtype!r}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    described = {"length": len(dataset), "dtype": dtype, **dataset.about()}
    stored = folder / STORED
    if stored.exists():
        before = json.loads(stored.read_text())
        if {**before, "length": 0} != {**described, "length": 0} or before["length"] > described["length"]:
            raise ValueError(f"{folder} holds the examples of another dataset: see {stored}")
    stored.write_text(json.dumps(described, indent=1))
    storing = _Storing(dataset, folder, dtype)
    options = {"worker_init_fn": _one_thread} if num_workers > 0 else {}
    for done, index in enumerate(DataLoader(storing, batch_size=None, num_workers=num_workers, **options), start=1):
        if log is not None and (done % 100 == 0 or done == len(storing)):
            log(f"{folder.name}: {done} of {len(storing)} written (example {int(index)})")
    return len(storing)


class StoredDataset(Dataset):
    """The examples :func:`store_examples` wrote to ``folder``, as items with the layout of :class:`ExampleDataset`.

    ``described`` is what was stored about them (their number, how the image is
    drawn, the layer offsets, the segments and scrolls they come from).
    ``length`` takes only the first examples, for a folder still being written.
    """

    def __init__(self, folder: str | os.PathLike[str], length: int | None = None) -> None:
        self.folder = Path(folder)
        self.described = json.loads((self.folder / STORED).read_text())
        self.length = int(self.described["length"]) if length is None else min(int(length), int(self.described["length"]))
        missing = _missing(self.folder, self.length)
        if missing:
            raise ValueError(f"{self.folder} lacks {len(missing)} of its {self.length} examples (the first: {missing[0]}); store them again")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < self.length:
            raise IndexError(f"example {index} of a dataset of {self.length}")
        item: dict[str, Any] = {}
        with np.load(_file_of(self.folder, int(index))) as stored:
            for name in stored.files:
                value = stored[name]
                if name == "image":
                    item[name] = torch.from_numpy(value.astype(np.float32))
                elif name == "cell":
                    item[name] = torch.from_numpy(value.astype(np.int64))
                elif name == "recipe":
                    item[name] = tuple((step, values) for step, values in json.loads(str(value)))
                elif name in LISTED:
                    item[name] = str(value)
                else:
                    item[name] = torch.from_numpy(value)
        return item
