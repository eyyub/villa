"""The torch dataset of examples, on a rolled sheet with a stand-in for the CT."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, replace

from collections import Counter

import threading
import pytest

torch = pytest.importorskip("torch")

from vesuvius.surface_verifier.dataset import (  # noqa: E402
    ExampleDataset,
    catalog_sources,
    collate_examples,
    example_loader,
    hold_out,
    seed_of,
    store_examples,
    Onward,
    StoredDataset,
    StreamDataset,
)
from vesuvius.surface_verifier.examples import ExampleSettings  # noqa: E402

from .test_data_render import SPACING, expected, plane_xyz, volume_path  # noqa: E402, F401
from .test_examples import RadiusAsCT, rolled_sheet  # noqa: E402

CELLS = ExampleSettings(cells=(6, 6), per_cell=16)
SCALE = ExampleSettings(image="scale", shape=(96, 96))


@dataclass(frozen=True)
class RolledSource:
    """A rolled sheet and its stand-in CT, opened where it is used (it is sent to worker processes)."""

    rows: int = 70
    name: str = "rolled"
    scroll: str = "one"

    def weight(self) -> float:
        return float(self.rows * 80)

    def open(self):
        return replace(rolled_sheet(self.rows, 80), source=self.name), RadiusAsCT()


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k] for k in a)


def test_an_item_is_one_example_and_depends_on_the_seed_and_the_index_only():
    dataset = ExampleDataset([RolledSource()], CELLS, length=50, seed=3)
    assert len(dataset) == 50
    item = dataset[7]
    assert item["image"].shape == (3, 96, 96) and item["image"].dtype == torch.float32
    for name in ("known", "candidate", "wrong"):
        assert item[name].shape == (96, 96) and item[name].dtype == torch.bool
    assert item["cell"].shape == (96, 96) and item["cell"].dtype == torch.int64
    for name in ("cell_known", "cell_candidate", "cell_wrong"):
        assert item[name].shape == (6, 6) and item[name].dtype == torch.bool
    assert item["index"] == 7 and item["segment"] == "rolled" and item["scroll"] == "one"
    assert item["recipe"][0][0] == "extension"
    assert item["corrupted"] == item["wrong"].any() == item["cell_wrong"].any()

    # The same example again, in any order, from a copy of the dataset, and from the whole Example.
    other = pickle.loads(pickle.dumps(dataset))
    assert same(other[9], dataset[9]) and same(other[7], item) and same(dataset[7], item)
    assert torch.equal(dataset.example(7).image, item["image"]) and dataset.example(7).sample.recipe == item["recipe"]
    # Another index or another seed is another example.
    assert not same(dataset[8], item)
    assert not same(ExampleDataset([RolledSource()], CELLS, length=50, seed=4)[7], item)
    assert seed_of(3, 7) == seed_of(3, 7) != seed_of(3, 8) and 0 <= seed_of(2**40, 2**40) < 2**63

    with pytest.raises(IndexError):
        dataset[50]
    with pytest.raises(ValueError, match="at least one segment"):
        ExampleDataset([], CELLS, length=1)
    with pytest.raises(ValueError, match="length must be"):
        ExampleDataset([RolledSource()], CELLS, length=0)
    with pytest.raises(ValueError, match="balance must be"):
        ExampleDataset([RolledSource()], CELLS, length=1, balance="segments")


def test_an_image_at_one_scale_has_no_masks_per_cell():
    item = ExampleDataset([RolledSource()], SCALE, length=4)[1]
    assert item["image"].shape == (3, 96, 96) and "cell_wrong" not in item and item["cell"].shape == (96, 96)


@pytest.mark.parametrize("workers", [0, 2])
def test_batches_are_the_same_with_and_without_worker_processes(workers):
    dataset = ExampleDataset([RolledSource(), RolledSource(rows=40, name="short")], CELLS, length=12, seed=1)
    batches = list(example_loader(dataset, batch_size=5, num_workers=workers, persistent_workers=False))
    assert [len(batch["index"]) for batch in batches] == [5, 5, 2]
    first = batches[0]
    assert first["image"].shape == (5, 3, 96, 96) and first["known"].shape == (5, 96, 96) and first["cell_wrong"].shape == (5, 6, 6)
    assert first["corrupted"].shape == (5,) and first["origin"].shape == (5, 2) and first["index"].tolist() == [0, 1, 2, 3, 4]
    assert len(first["segment"]) == len(first["scroll"]) == len(first["recipe"]) == 5
    assert first["image"][:, None].shape == (5, 1, 3, 96, 96)  # what a 3D convolution takes

    expected = [dataset[i] for i in range(12)]
    for batch in batches:
        assert same(batch, collate_examples([expected[i] for i in batch["index"].tolist()]))
    # Both segments are drawn, more often the one with more vertices; about half of the examples are corrupted.
    segments = [name for batch in batches for name in batch["segment"]]
    assert set(segments) == {"rolled", "short"} and segments.count("rolled") > segments.count("short")
    assert 3 <= sum(int(batch["corrupted"].sum()) for batch in batches) <= 9


def test_segments_of_several_scrolls_are_balanced_and_one_scroll_can_be_held_out():
    big = [RolledSource(rows=70, name="a1", scroll="A"), RolledSource(rows=40, name="a2", scroll="A"), RolledSource(rows=70, name="a3", scroll="A")]
    small = [RolledSource(rows=40, name="b1", scroll="B")]
    unseen = [RolledSource(rows=70, name="c1", scroll="C")]
    train, held = hold_out(big + small + unseen, "C")
    assert train == big + small and held == unseen
    with pytest.raises(ValueError, match="holding out 'D'"):
        hold_out(train, "D")
    with pytest.raises(ValueError, match="0 segments to train on"):
        hold_out(unseen, "C")

    # Every scroll is equally likely, and within a scroll a segment in proportion to its vertices.
    by_scroll = ExampleDataset(train, CELLS, length=40, seed=2)
    assert torch.allclose(by_scroll.weights(), torch.tensor([70, 40, 70, 180], dtype=torch.float64) / 360)
    # Or every vertex is equally likely, whatever its scroll.
    by_points = ExampleDataset(train, CELLS, length=40, seed=2, balance="points")
    assert torch.allclose(by_points.weights(), torch.tensor([70, 40, 70, 40], dtype=torch.float64) / 220)

    items = [by_scroll[i] for i in range(40)]
    scrolls = [item["scroll"] for item in items]
    assert all(item["segment"][0] == item["scroll"].lower() for item in items)
    assert 12 <= scrolls.count("A") <= 28 and scrolls.count("A") + scrolls.count("B") == 40
    assert {item["scroll"] for item in (ExampleDataset(held, CELLS, length=3)[i] for i in range(3))} == {"C"}

    # A process keeps only so many segments open, and gives the same examples.
    few = ExampleDataset(train, CELLS, length=40, seed=2, opened=1)
    assert all(same(few[i], items[i]) for i in range(8)) and len(few._open().items) == 1
    assert len(by_scroll._open().items) == 4


def test_sources_are_listed_from_the_catalog(monkeypatch):
    from vesuvius.surface_verifier import dataset
    from vesuvius.surface_verifier.data import SegmentRef

    listed = {"A": [("s3", ["v"]), ("s1", ["v"]), ("s2", []), ("s4", ["v"])], "B": [("t1", ["v"])], "C": [("u1", [])]}
    monkeypatch.setattr(dataset, "_catalog", lambda: "the catalog")  # read once, not per segment
    monkeypatch.setattr(dataset, "list_segments", lambda scroll, catalog=None: [{"segment_id": s, "volume_ids": v} for s, v in listed[scroll] if catalog == "the catalog"])
    monkeypatch.setattr(dataset, "find_segment", lambda scroll, segment, catalog=None: SegmentRef(f"{scroll}/{segment}", f"{scroll}/volume", scroll_id=scroll, segment_id=segment))

    sources = catalog_sources(["A", "B"], per_scroll=2, offsets=(-1.0, 0.0, 1.0), cache_dir="cache")
    assert [(s.scroll, s.ref.segment_id) for s in sources] == [("A", "s1"), ("A", "s3"), ("B", "t1")]
    assert all(s.offsets == (-1.0, 0.0, 1.0) and s.cache_dir == "cache" for s in sources)
    assert [s.ref.segment_id for s in catalog_sources({"A": ["s4"], "B": None})] == ["s4", "t1"]
    assert [s.ref.segment_id for s in catalog_sources(["A"])] == ["s1", "s3", "s4"]
    with pytest.raises(LookupError, match="C has no segment"):
        catalog_sources(["C"])
    train, held = hold_out(sources, "B")
    assert [s.scroll for s in train] == ["A", "A"] and [s.scroll for s in held] == ["B"]


def test_a_segment_source_reads_the_scan_and_shares_one_pyramid_per_scroll(volume_path, tmp_path):  # noqa: F811
    from vc_reader import tifxyz

    from vesuvius.surface_verifier.data import SegmentRef
    from vesuvius.surface_verifier.dataset import SegmentSource

    refs = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.tifxyz"
        tifxyz.write(path, tifxyz.Surface(plane_xyz(), scale=(1 / SPACING, 1 / SPACING)))
        refs.append(SegmentRef(surface_location=str(path), volume_location=volume_path, segment_id=name))
    sources = [SegmentSource(ref, offsets=(-2.0, 0.0, 2.0)) for ref in refs]
    assert pickle.loads(pickle.dumps(sources[0])) == sources[0]
    (_, one), (_, two) = (source.open() for source in sources)
    assert one.volume is two.volume  # opened once for the two segments

    clean = ExampleSettings(cells=(2, 2), per_cell=8, corrupted_share=0.0, augmentations=())
    batch = next(iter(example_loader(ExampleDataset(sources, clean, length=6), batch_size=6)))
    assert batch["image"].shape == (6, 3, 16, 16) and not batch["corrupted"].any()
    assert set(batch["segment"]) <= {"/a@", "/b@"}
    # The synthetic scan is linear across the plane, so each layer has one value where the surface is known.
    for layer, offset in enumerate((-2.0, 0.0, 2.0)):
        values = batch["image"][:, layer][batch["known"]]
        assert values.numel() and torch.allclose(values, torch.full_like(values, expected(offset)), atol=1e-3)
    assert (batch["image"][:, 1][~batch["known"]] == 0).all()


@pytest.mark.parametrize("workers", [0, 2])
def test_stored_examples_are_the_examples_of_the_dataset(tmp_path, workers):
    dataset = ExampleDataset([RolledSource(), RolledSource(rows=40, name="short", scroll="two")], CELLS, length=6, seed=4)
    lines = []
    assert store_examples(dataset, tmp_path / "set", num_workers=workers, dtype="float32", log=lines.append) == 6
    assert lines[-1].startswith("set: 6 of 6 written")
    stored = StoredDataset(tmp_path / "set")
    assert len(stored) == 6 and stored.described["image"] == "cells" and stored.described["scrolls"] == ["one", "two"]
    assert stored.described["segments"] == ["rolled", "short"] and stored.described["length"] == 6
    for index in range(6):
        assert same(stored[index], dataset[index])  # every entry, with its type: tensors, names, the recipe
    assert stored[3]["grid"].tolist() == list(dataset.example(3).sample.wrong.shape)
    # Batches from the files are batches from the dataset.
    from_files = list(example_loader(stored, batch_size=4, num_workers=workers, persistent_workers=False))
    assert [len(batch["index"]) for batch in from_files] == [4, 2]
    assert same(from_files[0], collate_examples([dataset[i] for i in range(4)]))
    with pytest.raises(IndexError):
        stored[6]

    # Nothing is made again when the files are there; a file that is missing is.
    assert store_examples(dataset, tmp_path / "set", dtype="float32") == 0
    (tmp_path / "set" / "0000002.npz").unlink()
    with pytest.raises(ValueError, match="lacks 1 of its 6 examples"):
        StoredDataset(tmp_path / "set")
    assert store_examples(dataset, tmp_path / "set", dtype="float32") == 1 and same(StoredDataset(tmp_path / "set")[2], dataset[2])
    assert not list((tmp_path / "set").glob("*.partial"))
    # A folder holds the examples of one dataset.
    with pytest.raises(ValueError, match="holds the examples of another dataset"):
        store_examples(ExampleDataset([RolledSource()], CELLS, length=6, seed=5), tmp_path / "set", dtype="float32")


def test_stored_slabs_can_be_rounded_to_whole_levels(tmp_path):
    class Levels(RadiusAsCT):
        """A stand-in CT with values from 0 to 255, like an 8-bit scan read with interpolation."""

        def render_points(self, xyz, normals, *, step=1.0):
            return (super().render_points(xyz, normals, step=step) * 7.3) % 255.0

    @dataclass(frozen=True)
    class LevelSource(RolledSource):
        def open(self):
            return super().open()[0], Levels()

    dataset = ExampleDataset([LevelSource()], SCALE, length=3)
    store_examples(dataset, tmp_path / "small")  # uint8
    store_examples(dataset, tmp_path / "exact", dtype="float32")
    small, exact = StoredDataset(tmp_path / "small"), StoredDataset(tmp_path / "exact")
    for index in range(3):
        rounded, item = small[index], dataset[index]
        assert rounded["image"].dtype == torch.float32 and torch.equal(rounded["image"], rounded["image"].round())
        assert float((rounded["image"] - item["image"]).abs().max()) <= 0.5 and not torch.equal(rounded["image"], item["image"])
        assert all(same({k: rounded[k]}, {k: item[k]}) for k in item if k != "image")
        assert "cell_wrong" not in rounded and torch.equal(exact[index]["image"], item["image"])
    files = {name: sum(f.stat().st_size for f in (tmp_path / name).glob("*.npz")) for name in ("small", "exact")}
    assert files["small"] < files["exact"]
    # Values that do not fit the type are refused, not clipped silently.
    with pytest.raises(ValueError, match="cannot be stored as uint8"):
        store_examples(ExampleDataset([RolledSource()], SCALE, length=1), tmp_path / "far")
    with pytest.raises(ValueError, match="dtype must be"):
        store_examples(dataset, tmp_path / "other", dtype="int8")


def test_a_streamed_dataset_makes_many_examples_of_each_block_and_never_repeats():
    sources = [RolledSource(), RolledSource(rows=40, name="short", scroll="two")]
    stream = StreamDataset(sources, CELLS, length=8, seed=4, places=4, reuse=3)
    assert len(stream) == 8
    # 4 blocks at a time; each serves 3 examples, then is replaced, one block after the other.
    numbers = [stream.place_of(index) for index in range(24)]
    assert numbers[:12] == [0, 1, 2, 3, 0, 1, 2, 7, 0, 1, 6, 7] and len(set(numbers)) == 10
    assert all(count <= 3 for count in Counter(numbers).values()) and Counter(numbers)[7] == 3
    for index in range(4, 400, 4):  # from 4 examples to the next 4, at most 2 blocks (4 / 3 rounded up) are replaced
        before = {stream.place_of(i) for i in range(index - 4, index)}
        assert len({stream.place_of(i) for i in range(index, index + 4)} - before) <= 2

    # Examples of one block show the same place of the same segment, each with its own extension and corruption.
    first, again = stream[0], stream[4]
    assert stream.place_of(0) == stream.place_of(4) and first["segment"] == again["segment"] and torch.equal(first["origin"], again["origin"])
    assert not torch.equal(first["candidate"], again["candidate"]) or first["recipe"] != again["recipe"]
    assert not torch.equal(stream[7]["origin"], stream[3]["origin"]) or stream[7]["segment"] != stream[3]["segment"]  # that block was replaced
    # An example depends on the seed, places, reuse and its index only, and there is one for every index.
    assert same(stream[4], StreamDataset(sources, CELLS, length=2, seed=4, places=4, reuse=3)[4]) and same(stream[100000], stream[100000])
    assert not same(stream[4], StreamDataset(sources, CELLS, length=8, seed=5, places=4, reuse=3)[4])
    with pytest.raises(IndexError):
        stream[-1]
    with pytest.raises(ValueError, match="places and reuse"):
        StreamDataset(sources, CELLS, length=8, reuse=0)

    # Passes of a loader take the next examples each time, the same with and without workers.
    passes = []
    for workers in (0, 2):
        loader = example_loader(stream, batch_size=4, num_workers=workers, sampler=Onward(8), persistent_workers=False)
        passes.append([batch for _ in range(2) for batch in loader])
    assert [batch["index"].tolist() for batch in passes[0]] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    assert all(same(a, b) for a, b in zip(*passes))
    assert list(Onward(3, first=5)) == [5, 6, 7]


def test_an_example_that_fails_is_made_again(monkeypatch):
    dataset = ExampleDataset([RolledSource()], CELLS, length=4)
    whole, calls = dataset[1], []
    make = ExampleDataset.example

    def failing_once(self, index):
        calls.append(index)
        if len(calls) == 1:
            raise OSError("the network")
        return make(self, index)

    monkeypatch.setattr(ExampleDataset, "example", failing_once)
    monkeypatch.setattr("vesuvius.surface_verifier.dataset.time.sleep", lambda seconds: calls.append(f"slept {seconds:g}"))
    assert same(dataset[1], whole) and calls == [1, "slept 5", 1]
    monkeypatch.setattr(ExampleDataset, "example", lambda self, index: (_ for _ in ()).throw(OSError("the network")))
    with pytest.raises(OSError):
        dataset[1]


def test_processes_of_a_stream_share_the_blocks_they_draw(tmp_path):
    opens = []

    @dataclass(frozen=True)
    class Counted(RolledSource):
        def open(self):
            opens.append(self.name)
            return super().open()

        def renderer(self):  # the CT alone, as a SegmentSource gives it
            return RadiusAsCT()

    sources = [Counted(), Counted(rows=40, name="short", scroll="two")]
    alone = StreamDataset(sources, CELLS, length=8, seed=4, places=4, reuse=3)
    first = StreamDataset(sources, CELLS, length=8, seed=4, places=4, reuse=3, blocks_dir=tmp_path / "blocks")
    items = [first[index] for index in range(12)]
    assert all(same(item, alone[index]) for index, item in enumerate(items))  # the folder changes no example
    names = sorted(path.name for path in (tmp_path / "blocks").iterdir())
    assert names == [f"4-{place}-0.npz" for place in sorted({first.place_of(index) for index in range(12)})]

    # Another process finds the blocks in the folder: it makes the same examples and opens no segment for them.
    opens.clear()
    second = StreamDataset(sources, CELLS, length=8, seed=4, places=4, reuse=3, blocks_dir=tmp_path / "blocks")
    assert all(same(second[index], item) for index, item in enumerate(items)) and opens == []
    which, block = second.block(first.place_of(0))
    assert block.shape == (15, 15) and block.source == sources[which].name  # 6 cells and room around them
    # A block that is not in the folder yet is drawn, which opens its segment once.
    second[12 * 40]
    assert len(opens) == 1
    # Files of blocks that are no longer in use are removed: the folder does not grow with the examples made.
    for index in range(0, 400):
        second.block(second.place_of(index))
    assert len(list((tmp_path / "blocks").iterdir())) <= 4 * 4 + 12 and not list((tmp_path / "blocks").glob("*.partial"))


def test_reading_ahead_changes_no_example_and_reads_the_coming_blocks_in_the_background():
    renders, opens = [], []

    class Counting(RadiusAsCT):
        def render_points(self, xyz, normals, *, step=1.0):
            renders.append(threading.current_thread() is threading.main_thread())
            return super().render_points(xyz, normals, step=step)

    @dataclass(frozen=True)
    class Counted(RolledSource):
        def open(self):
            opens.append(self.name)
            return replace(rolled_sheet(self.rows, 80), source=self.name), Counting()

        def renderer(self):
            return Counting()

    sources = [Counted(), Counted(rows=40, name="short", scroll="two")]
    plain = StreamDataset(sources, CELLS, length=8, seed=4, places=4, reuse=3)
    wanted = [plain[index] for index in range(10)]
    opens.clear(), renders.clear()
    ahead = StreamDataset(sources, CELLS, length=8, seed=4, places=4, reuse=3, ahead=6, threads=3)
    assert same(ahead[0], wanted[0])
    asked = ahead._threads()[2]
    assert set(asked) == {ahead.place_of(index) for index in range(7)}  # its own block and those of the 6 examples after it
    for future in list(asked.values()):
        future.result()
    assert renders.count(False) == len(asked) and renders.count(True) == 1  # one read a block in the background, one for the example
    assert all(same(ahead[index], wanted[index]) for index in range(1, 10))
    assert ahead.__getstate__()["_reading"] is None  # what runs in this process is not sent to a worker
    # A block that cannot be read ahead does not stop the thread; the example that needs it reports the error.
    broken = StreamDataset([Counted(rows=12, name="small")], CELLS, length=4, places=2, reuse=2, ahead=2)
    broken.retries = 0
    with pytest.raises(RuntimeError, match="no block could be drawn"):
        broken[0]


def test_the_number_of_vertices_of_each_segment_can_be_given():
    class Unread(RolledSource):
        def weight(self):
            raise AssertionError("the surface is not read to count its vertices")

    sources = [Unread(), Unread(rows=40, name="short", scroll="two")]
    given = ExampleDataset(sources, CELLS, length=4, seed=2, points=[70 * 80, 40 * 80])
    counted = ExampleDataset([RolledSource(), RolledSource(rows=40, name="short", scroll="two")], CELLS, length=4, seed=2)
    assert torch.equal(given.weights(), counted.weights()) and same(given[1], counted[1])
    assert counted.points_of() == (5600.0, 3200.0)
    with pytest.raises(ValueError, match="numbers of vertices"):
        ExampleDataset(sources, CELLS, length=4, points=[1.0])
