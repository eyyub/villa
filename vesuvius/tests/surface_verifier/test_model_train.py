"""The network, its measures and its training, on rolled sheets with a stand-in for the CT."""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from vesuvius.surface_verifier.dataset import ExampleDataset, collate_examples, example_loader  # noqa: E402
from vesuvius.surface_verifier.metrics import auroc, average_precision, binary_metrics  # noqa: E402
from vesuvius.surface_verifier.model import CandidateNet, candidates_of, inputs_of, labels_of  # noqa: E402
from vesuvius.surface_verifier.train import (  # noqa: E402
    TrainSettings,
    datasets_of,
    evaluate,
    fit,
    kind_of,
    load,
    load_run,
    loss_of,
    overfit,
    store_datasets,
    stored_datasets,
    usable,
)

from .test_dataset import CELLS, SCALE, RolledSource  # noqa: E402


def batch_of(settings, indices, seed=0):
    dataset = ExampleDataset([RolledSource()], settings, length=max(indices) + 1, seed=seed)
    return dataset, collate_examples([dataset[i] for i in indices])


def test_measures_are_exact_on_small_cases():
    score, label = torch.tensor([0.9, 0.8, 0.7, 0.6]), torch.tensor([True, False, True, False])
    assert auroc(score, label) == pytest.approx(0.75)  # 3 of the 4 (positive, negative) pairs are in order
    assert average_precision(score, label) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert auroc(label.float(), label) == 1.0 and average_precision(label.float(), label) == 1.0
    assert auroc(-score, label) == pytest.approx(0.25)
    # Equal scores carry no information: 0.5, and the share of positives.
    same = torch.full((6,), 0.3)
    mixed = torch.tensor([True, False, False, True, False, False])
    assert auroc(same, mixed) == pytest.approx(0.5) and average_precision(same, mixed) == pytest.approx(2 / 6)
    assert auroc(torch.tensor([0.5, 0.5, 0.1]), torch.tensor([True, False, False])) == pytest.approx(0.75)
    assert math.isnan(auroc(score, torch.zeros(4, dtype=torch.bool))) and math.isnan(average_precision(score, torch.zeros(4, dtype=torch.bool)))

    measures = binary_metrics(score, label, threshold=0.75)  # accepted: the first two
    assert measures["count"] == 4 and measures["positives"] == 2
    assert measures["accuracy"] == measures["precision"] == measures["recall"] == measures["specificity"] == measures["f1"] == 0.5
    assert measures["auroc"] == pytest.approx(0.75)
    none_called = binary_metrics(score, label, threshold=0.95)
    assert math.isnan(none_called["precision"]) and none_called["recall"] == 0 and none_called["specificity"] == 1


@pytest.mark.parametrize("settings", [CELLS, SCALE], ids=["cells", "scale"])
def test_the_candidates_of_a_batch_and_their_labels_are_those_of_its_examples(settings):
    dataset, batch = batch_of(settings, range(8))
    candidates = candidates_of(batch["cell"], batch["candidate"])
    labels = labels_of(batch, candidates)
    assert len(candidates) == len(labels) and candidates.of_pixel.numel() == int(batch["candidate"].sum())
    # A label is True for a correct candidate: the wrong ones are the negatives.
    expected = [(place, number, not wrong) for place in range(8) for number, wrong in sorted(dataset.example(place).labels().items())]
    assert list(zip(candidates.example.tolist(), candidates.cell.tolist(), labels.tolist())) == expected
    assert labels.any() and not labels.all()
    if settings.image == "cells":
        assert len(candidates) == int(batch["cell_candidate"].sum()) and int((~labels).sum()) == int(batch["cell_wrong"].sum())
    # Every pixel of a candidate points to it.
    pixel_example = batch["candidate"].nonzero()[:, 0]
    assert torch.equal(candidates.example[candidates.of_pixel], pixel_example)
    assert torch.equal(candidates.cell[candidates.of_pixel], batch["cell"][batch["candidate"]])


def test_the_network_reads_slabs_whatever_their_value_range_and_gives_one_logit_per_candidate():
    _, batch = batch_of(CELLS, range(4))
    inputs = inputs_of(batch["image"], batch["known"], batch["candidate"])
    assert inputs.shape == (4, 3 + 2, 96, 96)
    known = batch["known"][:, None].expand(-1, 3, -1, -1)
    for place in range(4):
        values = inputs[place, :3][known[place]]
        assert abs(float(values.mean())) < 1e-4 and float(values.std()) == pytest.approx(1.0, abs=1e-2)
    assert (inputs[:, :3][~known] == 0).all()
    assert torch.equal(inputs[:, 3] > 0, batch["known"]) and torch.equal(inputs[:, 4] > 0, batch["candidate"])
    # The same slab stored with another range (a 16-bit scan, say) reads the same.
    assert torch.allclose(inputs_of(batch["image"] * 257 + 1000, batch["known"], batch["candidate"]), inputs, atol=1e-3)

    torch.manual_seed(0)
    model = CandidateNet(3, width=8, features=16).eval()
    prediction = model(batch)
    assert prediction.logits.shape == (len(prediction.candidates),) and torch.isfinite(prediction.logits).all()
    assert ((prediction.probability() > 0) & (prediction.probability() < 1)).all()
    # An example's outputs do not depend on the other examples of its batch.
    alone = model({name: value[2:3] for name, value in batch.items() if isinstance(value, torch.Tensor)})
    assert torch.allclose(alone.logits, prediction.logits[prediction.candidates.example == 2], atol=1e-5)
    # The image need not be a multiple of the network's strides, and a loss reaches every weight.
    _, odd = batch_of(SCALE, range(2))
    odd = {name: value[:, ..., :91, :77] if isinstance(value, torch.Tensor) and value.dim() >= 3 else value for name, value in odd.items()}
    loss, _, _ = loss_of(model.train(), odd)
    loss.backward()
    assert all(weight.grad is not None and torch.isfinite(weight.grad).all() for weight in model.parameters())


def test_one_batch_can_be_fitted_exactly():
    _, batch = batch_of(CELLS, [2, 5])  # a corrupted example and a clean one
    labels = labels_of(batch)
    assert labels.any() and not labels.all()
    torch.manual_seed(0)
    model = CandidateNet(3, width=8, features=16)
    history = overfit(model, batch, steps=150, lr=3e-3)
    assert len(history) == 150 and history[0]["loss"] > 0.3
    assert history[-1]["loss"] < 0.02 and history[-1]["accuracy"] == 1.0
    measures = evaluate(model, [batch])
    assert measures["candidate"]["accuracy"] == 1.0 and measures["candidate"]["auroc"] == 1.0 and measures["loss"] < 0.02
    # One of the two examples is correct (the clean one), and each is scored by its lowest candidate.
    assert measures["example"]["count"] == 2 and measures["example"]["positives"] == 1 and measures["example"]["accuracy"] == 1.0
    assert measures["correct_rejected_in_clean"] == 0.0 and list(measures["wrong_rejected_by_kind"].values()) == [1.0]
    # The sigmoid is the probability of being correct: high for the correct candidates, low for the wrong ones.
    prediction = model.eval()(batch)
    correct = labels_of(batch, prediction.candidates)
    assert prediction.probability()[correct].min() > 0.9 and prediction.probability()[~correct].max() < 0.1
    assert torch.equal(correct, ~batch["cell_wrong"][batch["cell_candidate"]])


def test_training_evaluates_on_scrolls_seen_and_on_the_scroll_held_out(tmp_path):
    sources = [RolledSource(name="a1", scroll="A"), RolledSource(rows=40, name="b1", scroll="B"), RolledSource(name="c1", scroll="C")]
    datasets = datasets_of(sources, "C", CELLS, length=8, evaluation_length=4, seed=5)
    assert {name: len(dataset) for name, dataset in datasets.items()} == {"train": 8, "seen": 4, "held_out": 4}
    assert {datasets["held_out"][i]["scroll"] for i in range(4)} == {"C"}
    assert {datasets[name][i]["scroll"] for name in ("train", "seen") for i in range(4)} <= {"A", "B"}
    assert datasets["train"][0]["index"] == datasets["seen"][0]["index"] and not torch.equal(datasets["train"][0]["image"], datasets["seen"][0]["image"])

    loaders = {name: example_loader(dataset, batch_size=4) for name, dataset in datasets.items()}
    torch.manual_seed(0)
    model = CandidateNet(3, width=8, features=16)
    lines = []
    history = fit(model, loaders["train"], {"seen": loaders["seen"], "held_out": loaders["held_out"]},
                  TrainSettings(epochs=2, evaluate_every=2, log_every=1), out_dir=tmp_path, log=lines.append)
    assert len(lines) == 2 * 2 + 2 and "batch    2" in lines[1] and "held_out: loss" in lines[-1]  # two batches an epoch, then the epoch
    assert [record["epoch"] for record in history] == [1, 2] and "seen" not in history[0]
    last = history[-1]
    assert math.isfinite(last["train_loss"]) and last["held_out"]["examples"] == 4
    for name in ("seen", "held_out"):
        assert set(last[name]) == {"examples", "loss", "candidate", "extension", "example", "wrong_rejected_by_kind",
                                   "correct_rejected_in_clean", "correct_rejected_in_corrupted"}
        assert last[name]["candidate"]["count"] > 0 and math.isfinite(last[name]["loss"])
    assert [json.loads(line)["epoch"] for line in (tmp_path / "history.jsonl").read_text().splitlines()] == [1, 2]

    # A run stopped after its second epoch and gone on with gives the network of a run that was not stopped.
    from vesuvius.surface_verifier.train import epochs_done, load

    def trained(folder, epochs, resume=False):
        torch.manual_seed(0)
        model = CandidateNet(3, width=8, features=16)
        return fit(model, example_loader(datasets["train"], batch_size=4), {"seen": loaders["seen"]}, TrainSettings(epochs=epochs),
                   out_dir=folder, log=None, resume=resume)

    assert epochs_done(tmp_path / "stopped") == 0
    trained(tmp_path / "whole", 3)
    trained(tmp_path / "stopped", 2)
    assert epochs_done(tmp_path / "stopped") == 2
    with (tmp_path / "stopped" / "history.jsonl").open("a") as file:  # an epoch whose network was not written is not kept
        file.write(json.dumps({"epoch": 3, "train_loss": 0.0}) + "\n")
    history = trained(tmp_path / "stopped", 3, resume=True)
    assert [record["epoch"] for record in history] == [1, 2, 3] and history[2]["train_loss"] != 0.0
    assert [json.loads(line)["epoch"] for line in (tmp_path / "stopped" / "history.jsonl").read_text().splitlines()] == [1, 2, 3]
    whole, stopped = load(tmp_path / "whole" / "model.pt")[0], load(tmp_path / "stopped" / "model.pt")[0]
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(whole.state_dict().values(), stopped.state_dict().values()))
    with pytest.raises(ValueError, match="network"):
        fit(CandidateNet(3, width=16, features=16), loaders["train"], {}, TrainSettings(epochs=3), out_dir=tmp_path / "stopped", log=None, resume=True)

    # The network written is the network trained.
    again, stored = load(tmp_path / "model.pt")
    assert stored["epoch"] == 2 and stored["config"] == model.config
    batch = next(iter(loaders["held_out"]))
    assert torch.allclose(again.eval()(batch).logits, model.eval()(batch).logits)
    with pytest.raises(ValueError, match="no batch"):
        evaluate(model, [])
    assert kind_of((("extension", {}), ("Shift", {})), True) == "Shift" and kind_of((("extension", {}), ("Displace", {})), False) == "clean"


def test_a_run_on_stored_examples_trains_keeps_its_best_network_and_is_loaded_back(tmp_path):
    from vesuvius.surface_verifier.__main__ import build_parser, cmd_train

    sources = [RolledSource(name="a1", scroll="A"), RolledSource(rows=40, name="b1", scroll="B"), RolledSource(name="c1", scroll="C")]
    made = datasets_of(sources, "C", CELLS, length=8, evaluation_length=4, seed=5)
    written = store_datasets(made, tmp_path / "examples", dtype="float32")
    assert written == {"train": 8, "seen": 4, "held_out": 4}
    stored = stored_datasets(tmp_path / "examples")
    assert {name: len(dataset) for name, dataset in stored.items()} == written
    assert stored["held_out"].described["scrolls"] == ["C"] and stored["train"].described["scrolls"] == ["A", "B"]

    args = build_parser().parse_args([
        "train", "--stored", str(tmp_path / "examples"), "--out", str(tmp_path / "run"), "--epochs", "3", "--batch-size", "4",
        "--workers", "0", "--width", "8", "--device", "cpu", "--lr", "0.003",
    ])
    assert args.func is cmd_train and args.scrolls is None
    cmd_train(args)
    history = [json.loads(line) for line in (tmp_path / "run" / "history.jsonl").read_text().splitlines()]
    assert [record["epoch"] for record in history] == [1, 2, 3] and all(record["held_out"]["examples"] == 4 for record in history)
    described = json.loads((tmp_path / "run" / "run.json").read_text())
    assert described["held_out"] == "C" and described["length"] == 8 and described["image"] == "cells" and described["layers"] == 3

    # best.pt is the network of the epoch with the lowest loss on the scrolls seen; model.pt the last one.
    _, last = load(tmp_path / "run" / "model.pt")
    _, best = load(tmp_path / "run" / "best.pt")
    lowest = min(history, key=lambda record: record["seen"]["loss"])
    assert last["epoch"] == 3 and best["epoch"] == lowest["epoch"] and best["record"]["seen"]["loss"] == lowest["seen"]["loss"]

    # The run is loaded back with the stored examples, without the sources.
    model, datasets, about = load_run(tmp_path / "run", checkpoint="best.pt")
    assert about["epoch"] == best["epoch"] and about["checkpoint"] == "best.pt" and not model.training
    assert torch.equal(datasets["train"][3]["image"], made["train"][3]["image"])
    with pytest.raises(SystemExit, match="--scrolls names"):
        cmd_train(build_parser().parse_args(["train", "--out", str(tmp_path / "none")]))


def test_segments_that_give_no_example_are_left_out():
    lines = []
    good, small = RolledSource(), RolledSource(rows=12, name="small")  # 12 rows cannot hold a block
    assert usable([good, small], CELLS, lines.append) == [good]
    assert len(lines) == 1 and lines[0].startswith("left out ")


def test_the_store_command_is_parsed():
    from vesuvius.surface_verifier.__main__ import build_parser, cmd_store

    args = build_parser().parse_args(["store", "--scrolls", "A", "B", "--held-out", "C", "--length", "100", "--evaluation-length", "10", "--out", "x"])
    assert args.func is cmd_store and args.dtype == "uint8" and args.workers == 8 and args.length == 100 and args.image == "cells"


def test_the_train_command_is_parsed():
    from vesuvius.surface_verifier.__main__ import build_parser, cmd_train

    args = build_parser().parse_args(["train", "--scrolls", "A", "B", "--held-out", "C", "--out", "runs/x", "--image", "scale", "--overfit", "1"])
    assert args.func is cmd_train and args.scrolls == ["A", "B"] and args.held_out == "C" and args.image == "scale"
    assert args.overfit == 1 and args.layers == 33 and args.per_scroll == 2 and args.balance == "scroll"


def test_a_network_that_judges_every_square_has_no_candidates(tmp_path):
    from vesuvius.surface_verifier.model import every_square
    from vesuvius.surface_verifier.train import save

    dataset, batch = batch_of(CELLS, [0, 1, 2, 3])
    assert any(batch["corrupted"]) and (batch["known"] & ~batch["candidate"]).any()
    torch.manual_seed(0)
    told, every = CandidateNet(3, width=8).eval(), CandidateNet(3, width=8, every_square=True).eval()
    squares = candidates_of(batch["cell"], batch["known"])
    other = {**batch, "candidate": torch.roll(batch["candidate"], 20, dims=2) & batch["known"]}
    with torch.no_grad():
        # One output for every square with a surface, the same whatever the candidates of the batch are.
        prediction = every(batch)
        assert len(prediction.logits) == len(squares) > len(candidates_of(batch["cell"], batch["candidate"]))
        assert torch.equal(every(other).logits, prediction.logits) and not torch.equal(told(other).logits[:4], told(batch).logits[:4])
        loss, _, labels = loss_of(every, batch)
    # A square is wrong when the corruption moved it, and every other square is correct: those of the current segment too.
    assert len(labels) == len(squares) and int((~labels).sum()) == int((~labels_of(batch)).sum()) > 0
    assert torch.equal(labels, labels_of(every_square(batch))) and every.prepared(every.prepared(batch))["candidate"] is batch["known"]
    assert told.prepared(batch) is batch and math.isfinite(float(loss))
    # The measures over the squares of the extension are kept, to compare with a network that is told the candidates.
    measures, usual = evaluate(every, [batch]), evaluate(told, [batch])
    assert measures["candidate"]["count"] == len(squares) and measures["extension"]["count"] == usual["candidate"]["count"]
    assert usual["extension"] == usual["candidate"] and measures["extension"]["positives"] == usual["candidate"]["positives"]
    # A stored network says which it is; one stored before this choice existed is told the candidates.
    save(tmp_path / "every.pt", every)
    again, _ = load(tmp_path / "every.pt")
    assert again.config["every_square"] is True and CandidateNet(**{k: v for k, v in told.config.items() if k != "every_square"}).config["every_square"] is False
