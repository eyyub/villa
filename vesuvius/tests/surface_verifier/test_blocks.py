"""Blocks stored with the scan around them, on a rolled sheet in a scan whose voxels are a formula."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vesuvius.surface_verifier.blocks import BRICK, BlockDataset, BlockLoader, StoredScan, _Chunks, bricks_around, read_block, store_blocks  # noqa: E402
from vesuvius.surface_verifier.dataset import ExampleDataset, Onward, StreamDataset, example_loader  # noqa: E402
from vesuvius.surface_verifier.examples import make_example  # noqa: E402

from .test_dataset import RolledSource, same  # noqa: E402
from .test_examples import CELLS, SCALE, rolled_sheet  # noqa: E402

OFFSETS = (-2.0, 0.0, 2.0)


def voxel(z, y, x):
    return 1 + (3 * z + 5 * y + 7 * x) % 200  # never 0: 0 is where a scan holds nothing


class Formula:
    """Reads the scan by its formula, with its own trilinear interpolation: what a stored block must reproduce."""

    def render_points(self, xyz, normals, *, step=1.0):
        layers = []
        for offset in OFFSETS:
            at = np.nan_to_num((np.asarray(xyz, np.float64) + offset * np.asarray(normals, np.float64))[..., ::-1])  # z, y, x
            low = np.floor(at).astype(np.int64)
            part = at - low
            value = np.zeros(at.shape[:-1])
            for corner in np.ndindex(2, 2, 2):
                weight = np.prod([part[..., axis] if corner[axis] else 1 - part[..., axis] for axis in range(3)], axis=0)
                value += weight * voxel(*(low[..., axis] + corner[axis] for axis in range(3)))
            layers.append(value)
        return np.stack(layers).astype(np.float32)


@dataclass(frozen=True)
class VoxelSource(RolledSource):
    """A rolled sheet in a scan of voxels, as a :class:`~vesuvius.surface_verifier.dataset.SegmentSource` gives them."""

    empty: bool = False

    def scan_shape(self):
        return (4096, 4096, 4096)

    def voxels(self, low, high):
        z, y, x = np.meshgrid(*(np.arange(a, b) for a, b in zip(low, high)), indexing="ij")
        return np.zeros(z.shape, np.uint8) if self.empty else voxel(z, y, x).astype(np.uint8)

    def open(self):
        return replace(rolled_sheet(self.rows, 80), source=self.name), Formula()


def stream(*sources, seed=3):
    return StreamDataset(list(sources) or [VoxelSource()], CELLS, length=1, seed=seed, places=1, reuse=1)


@pytest.mark.parametrize("settings", [CELLS, SCALE], ids=["cells", "scale"])
def test_examples_made_from_a_stored_block_are_those_read_from_the_scan(tmp_path, settings):
    assert store_blocks(stream(), tmp_path, length=2) == (2, 0)
    compared = 0
    for place in range(2):
        block, scan, scroll = read_block(tmp_path / f"{place:07d}.npz", OFFSETS)
        assert scroll == "one" and block.source == "rolled" and block.xyz.shape == stream().block(place)[1].xyz.shape
        for seed in range(6):
            made = make_example([block], [scan], torch.Generator().manual_seed(seed), settings, blocks=lambda number: (0, block))
            if scan.missing:
                continue
            read = make_example([block], [Formula()], torch.Generator().manual_seed(seed), settings, blocks=lambda number: (0, block))
            # The formula jumps from 200 to 1, so the rounding of a coordinate to float32 shows as up to a few hundredths.
            assert torch.allclose(made.image, read.image, atol=0.1) and float(made.image.max()) > 1
            assert all(torch.equal(getattr(made, name), getattr(read, name)) for name in ("known", "candidate", "wrong", "cell"))
            compared += 1
    assert compared >= 6


def test_only_the_scan_near_the_block_is_stored_and_voxels_that_are_not_are_reported(tmp_path):
    store_blocks(stream(), tmp_path, length=1)
    block, scan, _ = read_block(tmp_path / "0000000.npz", OFFSETS)
    with np.load(tmp_path / "0000000.npz") as stored:
        index = stored["index"]
        assert stored["bricks"].shape == (len(index), BRICK, BRICK, BRICK) and stored["bricks"].dtype == np.uint8
        assert np.array_equal(index, bricks_around(block, BRICK, (4096, 4096, 4096)))
        z, y, x = index[0] * BRICK
        assert stored["bricks"][0][1, 2, 3] == voxel(z + 1, y + 2, x + 3)
    assert len(index) < np.prod(index.max(axis=0) - index.min(axis=0) + 1)  # fewer than the whole box around a rolled sheet
    normals = np.zeros_like(block.xyz) + (0.0, 1.0, 0.0)
    assert scan.render_points(block.xyz, normals).shape == (3, *block.shape) and scan.missing == 0
    far = scan.render_points(block.xyz + 500.0, normals)
    assert np.isnan(far).all() and scan.missing == far.size
    with pytest.raises(ValueError, match="level-0"):
        scan.render_points(block.xyz, normals, step=2.0)
    with pytest.raises(ValueError, match="reach"):
        bricks_around(block, BRICK + 1, (4096, 4096, 4096))


def test_a_block_where_the_scan_holds_nothing_is_skipped(tmp_path):
    assert store_blocks(stream(VoxelSource(empty=True)), tmp_path, length=3) == (0, 3)
    assert sorted(path.name for path in tmp_path.glob("*.skip")) == ["0000000.skip", "0000001.skip", "0000002.skip"]
    assert not list(tmp_path.glob("*.npz"))
    with pytest.raises(ValueError, match="no block"):
        BlockDataset(tmp_path, CELLS, length=4, offsets=OFFSETS)
    assert store_blocks(stream(VoxelSource(empty=True)), tmp_path, length=3) == (0, 0)  # they are not tried again


def test_a_block_dataset_makes_examples_that_depend_on_the_seed_and_the_index_only(tmp_path):
    sources = (VoxelSource(), VoxelSource(rows=40, name="short", scroll="two"))
    assert store_blocks(stream(*sources), tmp_path, length=3) == (3, 0)
    assert store_blocks(stream(*sources), tmp_path, length=3) == (0, 0)  # a run that stopped goes on where it was
    assert store_blocks(stream(*sources), tmp_path, length=4, num_workers=2) == (1, 0)  # and a folder is made longer, by processes
    assert store_blocks(stream(*sources), tmp_path, length=5, threads=2) == (1, 0)  # or by threads of this process
    with pytest.raises(ValueError, match="another dataset"):
        store_blocks(stream(*sources, seed=4), tmp_path, length=5)

    data = BlockDataset(tmp_path, CELLS, length=12, seed=5, reuse=3, offsets=OFFSETS)
    assert len(data) == 12 and data.places == [0, 1, 2, 3, 4] and data.described["scrolls"] == ["one", "two"]
    items = [data[index] for index in range(30)]
    reference = ExampleDataset([VoxelSource()], CELLS, length=1)[0]
    assert items[0].keys() == reference.keys() and items[0]["image"].shape == (3, 96, 96)
    assert {item["scroll"] for item in items} <= {"one", "two"} and any(item["corrupted"] for item in items)
    # Three examples in a row are of one block; the five blocks are all used before one comes again, then in another order.
    places = [data.place_of(index) for index in range(30)]
    assert all(len(set(places[at : at + 3])) == 1 for at in range(0, 30, 3))
    assert sorted(places[0:15:3]) == sorted(places[15:30:3]) == [0, 1, 2, 3, 4]
    assert not same(items[0], items[1]) and not same(items[0], items[15])
    # The same example again from a copy, in any order, and from worker processes; another seed gives another one.
    other = pickle.loads(pickle.dumps(data))
    assert same(other[7], items[7]) and same(other[2], items[2]) and same(data[29], items[29])
    assert not same(BlockDataset(tmp_path, CELLS, length=12, seed=6, reuse=3, offsets=OFFSETS)[7], items[7])
    loader = example_loader(data, 4, num_workers=2, sampler=Onward(len(data)))
    for _ in range(2):  # the second pass goes on with new examples
        batches = list(loader)
    assert [int(index) for batch in batches for index in batch["index"]] == list(range(12, 24))
    assert torch.equal(batches[0]["image"][1], items[13]["image"])
    # Fewer blocks, or the other image, from the same folder.
    assert BlockDataset(tmp_path, CELLS, length=4, blocks=2, offsets=OFFSETS).places == [0, 1]
    assert BlockDataset(tmp_path, SCALE, length=4, offsets=OFFSETS)[0]["image"].shape == (3, 96, 96)


def test_a_block_loader_reads_a_block_once_for_all_its_examples_and_mixes_the_blocks_in_a_batch(tmp_path):
    sources = (VoxelSource(), VoxelSource(rows=40, name="short", scroll="two"))
    store_blocks(stream(*sources), tmp_path, length=4)
    data = BlockDataset(tmp_path, CELLS, length=24, seed=5, reuse=6, offsets=OFFSETS)
    # A worker is handed the examples of one block at a time, pass after pass.
    chunks = _Chunks(10, 4)
    assert list(chunks) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]] and list(chunks) == [[10, 11], [12, 13, 14, 15], [16, 17, 18, 19]]
    loader = BlockLoader(data, 4, num_workers=2, mixed=12, seed=1)
    first = list(loader)
    indices = [int(index) for batch in first for index in batch["index"]]
    assert len(loader) == len(first) == 6 and all(len(batch["index"]) == 4 for batch in first)
    assert sorted(indices) == list(range(24)) and indices != list(range(24))  # every example of the pass once, mixed
    assert any(len({data.place_of(int(index)) for index in batch["index"]}) > 1 for batch in first)
    assert torch.equal(first[0]["image"][0], data[indices[0]]["image"]) and first[0]["image"].shape == (4, 3, 96, 96)
    assert sorted(int(index) for batch in loader for index in batch["index"]) == list(range(24, 48))  # the next pass goes on
    # The same batches without worker processes; other ones with another seed.
    same_data = BlockDataset(tmp_path, CELLS, length=24, seed=5, reuse=6, offsets=OFFSETS)
    assert [int(index) for batch in BlockLoader(same_data, 4, mixed=12, seed=1) for index in batch["index"]] == indices
    assert [int(index) for batch in BlockLoader(same_data, 4, mixed=12, seed=2) for index in batch["index"]] != indices
    # A pass that is not a whole number of batches; nothing mixed gives the examples in their order.
    short = BlockLoader(BlockDataset(tmp_path, CELLS, length=10, reuse=4, offsets=OFFSETS), 4, mixed=0)
    assert [len(batch["index"]) for batch in short] == [4, 4, 2]
    # A loader told that a pass was given goes on with the batches of the next pass: a run that was stopped goes on.
    whole, later = BlockLoader(same_data, 4, mixed=12, seed=1), BlockLoader(same_data, 4, mixed=12, seed=1)
    list(whole)
    later.skip(1)
    assert [batch["index"].tolist() for batch in later] == [batch["index"].tolist() for batch in whole]


def test_an_example_that_does_not_fit_the_stored_scan_is_drawn_again(tmp_path):
    store_blocks(stream(), tmp_path, length=1)
    data = BlockDataset(tmp_path, CELLS, length=4, offsets=(-2.0, 0.0, 2.0))
    assert all(np.isfinite(data[index]["image"].numpy()).all() for index in range(4))
    # Layers far from the sheet lie outside the stored scan: no example can be made, and that is an error, not an image with holes.
    wide = BlockDataset(tmp_path, CELLS, length=4, offsets=(-300.0, 0.0, 300.0), attempts=2)
    with pytest.raises(RuntimeError, match="stored"):
        wide[0]
    assert isinstance(StoredScan(np.ones((1, BRICK, BRICK, BRICK), np.uint8), np.array([[0, 0, 0]])).values, np.ndarray)


def test_a_block_of_which_no_example_can_be_made_is_left_for_another_block(tmp_path, monkeypatch):
    import vesuvius.surface_verifier.blocks as module

    store_blocks(stream(), tmp_path, length=3)
    data = BlockDataset(tmp_path, CELLS, length=6, reuse=2, offsets=OFFSETS)
    bad, tried = data.place_of(0), []

    def made(patches, renderers, generator, settings, *, blocks):
        tried.append(data._read[0])
        if tried[-1] == bad:
            raise RuntimeError("no example could be made")
        return make_example(patches, renderers, generator, settings, blocks=blocks)

    monkeypatch.setattr(module, "make_example", made)
    data.example(0)
    # One round of attempts on the block, not ``attempts`` rounds: then the block of the next turn.
    assert tried[0] == bad and tried[-1] != bad and len(tried) == len(set(zip(tried, range(len(tried))))) and tried.count(bad) < data.attempts
    assert all(a != b or a != bad for a, b in zip(tried, tried[1:])) or tried.count(bad) <= 3


def test_a_run_trains_on_stored_blocks_with_either_image_and_is_loaded_back(tmp_path):
    pytest.importorskip("torchvision")
    import json

    from vesuvius.surface_verifier.__main__ import build_parser, cmd_blocks, cmd_train
    from vesuvius.surface_verifier.train import load_run

    for number, (name, sources) in enumerate({
        "train": (VoxelSource(name="a1", scroll="A"), VoxelSource(rows=40, name="b1", scroll="B")),
        "seen": (VoxelSource(name="a1", scroll="A"), VoxelSource(rows=40, name="b1", scroll="B")),
        "held_out": (VoxelSource(name="c1", scroll="C"),),
    }.items()):
        store_blocks(stream(*sources, seed=number), tmp_path / "blocks" / name, length=3)
    for image in ("cells", "scale"):
        out = tmp_path / image
        cmd_train(build_parser().parse_args([
            "train", "--blocks", str(tmp_path / "blocks"), "--image", image, "--layers", "3", "--layer-spacing", "2", "--length", "8",
            "--evaluation-length", "4", "--reuse", "2", "--out", str(out), "--epochs", "2", "--batch-size", "4", "--workers", "0",
            "--width", "8", "--device", "cpu",
        ]))
        history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
        assert [record["epoch"] for record in history] == [1, 2] and all(record["held_out"]["examples"] == 4 for record in history)
        described = json.loads((out / "run.json").read_text())
        assert described["held_out"] == "C" and described["image"] == image and described["train_blocks"] == 3 and described["reuse"] == 2
        assert described["offsets"] == [-2.0, 0.0, 2.0] and described["scrolls"] == ["A", "B", "C"]
        # The two evaluation sets were written once as examples, next to the blocks, and are read from there.
        kept = tmp_path / "blocks" / "examples" / f"{image}_3x2_4_seed0"
        assert all(len(list((kept / name).glob("*.npz"))) == 4 for name in ("seen", "held_out"))
        model, datasets, about = load_run(out)
        assert datasets["seen"].folder == kept / "seen" and datasets["seen"].described["blocks"] == 3
        assert about["epoch"] == 2 and not model.training and len(datasets["held_out"]) == 4
        if image == "cells":  # the run goes on to a third epoch, and what it wrote of the first two is kept
            before = (out / "history.jsonl").read_text()
            cmd_train(build_parser().parse_args([
                "train", "--blocks", str(tmp_path / "blocks"), "--image", image, "--layers", "3", "--layer-spacing", "2", "--length", "8",
                "--evaluation-length", "4", "--reuse", "2", "--out", str(out), "--epochs", "3", "--batch-size", "4", "--workers", "0",
                "--width", "8", "--device", "cpu", "--resume",
            ]))
            after = (out / "history.jsonl").read_text()
            assert after.startswith(before) and [json.loads(line)["epoch"] for line in after.splitlines()] == [1, 2, 3]
            assert load_run(out)[2]["epoch"] == 3
        again = BlockDataset(tmp_path / "blocks" / "train", CELLS if image == "cells" else SCALE, length=8, reuse=2, offsets=OFFSETS)
        assert datasets["train"][5]["image"].shape[0] == 3 and datasets["train"].place_of(5) == again.place_of(5)

    args = build_parser().parse_args(["blocks", "--scrolls", "A", "B", "--held-out", "C", "--length", "100", "--evaluation-length", "10", "--out", "x"])
    assert args.func is cmd_blocks and args.reach == 32 and args.threads == 6 and args.workers == 0 and args.max_empty == 0.1
