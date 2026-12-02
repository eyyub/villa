"""Training and evaluating :class:`~.model.CandidateNet` on batches of :mod:`.dataset`.

* :func:`loss_of`: the loss of one batch, binary cross-entropy over its candidates.
* :func:`evaluate`: the measures of :mod:`.metrics` over a loader, per candidate
  and per example, and the recall for each kind of corruption.
* :func:`fit`: the training loop, with evaluations and a file to continue from.
* :func:`overfit`: training on one batch again and again, to check that the
  whole chain can learn: its loss must go to zero.
* :func:`datasets_of`: a training set, new draws from the scrolls trained on,
  and draws from a scroll held out. :func:`store_datasets` writes the three to
  a folder once and :func:`stored_datasets` reads them back, to train without
  reading the CT again.

``python -m vesuvius.surface_verifier train`` runs these from the command line.
It keeps the CT chunks it reads in a disk cache with a cap; a training set whose
chunks do not fit under the cap downloads some of them again in every epoch.
This module needs torch and torchvision (the ``models`` extra).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

from .dataset import ExampleDataset, Source, StoredDataset, StreamDataset, hold_out, name_of
from .examples import ExampleSettings
from .metrics import binary_metrics
from .model import CandidateNet, Prediction, labels_of


@dataclass(frozen=True)
class TrainSettings:
    """``epochs`` passes over the training loader with AdamW; an evaluation every ``evaluate_every`` epochs.

    With ``log_every``, the mean loss so far is also logged every that many
    batches of an epoch. ``best_on`` names the evaluation whose lowest loss
    decides which network is also written as ``best.pt``.
    """

    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-4
    evaluate_every: int = 1
    seed: int = 0
    log_every: int = 0
    best_on: str = "seen"


def to_device(batch: Mapping[str, Any], device: torch.device | str) -> dict[str, Any]:
    """``batch`` with its tensors on ``device``; lists stay as they are."""
    return {name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value for name, value in batch.items()}


def loss_of(model: CandidateNet, batch: Mapping[str, Any]) -> tuple[torch.Tensor, Prediction, torch.Tensor]:
    """The mean binary cross-entropy over the batch's candidates, the prediction, and the labels (True: correct)."""
    batch = model.prepared(batch)
    prediction = model(batch)
    labels = labels_of(batch, prediction.candidates)
    return F.binary_cross_entropy_with_logits(prediction.logits, labels.to(prediction.logits.dtype)), prediction, labels


def kind_of(recipe: Sequence[tuple[str, dict]], corrupted: bool) -> str:
    """The name of the corruption that made an example, ``"clean"`` without one."""
    return recipe[1][0] if corrupted and len(recipe) > 1 else "clean"


@torch.no_grad()
def evaluate(model: CandidateNet, batches: Iterable[Mapping[str, Any]], device: torch.device | str = "cpu", threshold: float = 0.5) -> dict[str, Any]:
    """The measures of ``model`` over ``batches``.

    A candidate is accepted when its probability of being correct is above
    ``threshold`` and rejected otherwise. ``loss`` is the mean cross-entropy
    per candidate. ``candidate`` are the measures of
    :func:`~.metrics.binary_metrics` with one item per candidate, the correct
    ones as positives: ``precision`` is the share of accepted candidates that
    are correct, ``recall`` the share of correct candidates accepted,
    ``specificity`` the share of wrong candidates rejected. ``example`` are the
    same with one item per example: its score is the lowest of its candidates
    and it is correct when all its candidates are. ``wrong_rejected_by_kind``
    is the share of wrong candidates rejected, for the examples of each kind of
    corruption; ``correct_rejected_in_clean`` and
    ``correct_rejected_in_corrupted`` are the shares of correct candidates
    rejected in examples without and with a corruption. ``extension`` are the
    measures of ``candidate`` over the candidates of the batches as they were
    made: the same thing for a network that is told the candidates, and what
    compares with it for a network that judges every square.
    """
    was_training = model.training
    model.eval()
    scores, labels, of_example, kinds, loss, examples, extensions = [], [], [], [], 0.0, 0, []
    for batch in batches:
        batch = to_device(batch, device)
        judged = model.prepared(batch)
        value, prediction, label = loss_of(model, judged)
        extension = torch.zeros(len(label), dtype=torch.bool, device=label.device)
        extension[prediction.candidates.of_pixel[batch["candidate"][judged["candidate"]]]] = True
        extensions.append(extension.cpu())
        loss += float(value) * len(label)
        scores.append(prediction.probability().cpu())
        labels.append(label.cpu())
        of_example.append(prediction.candidates.example.cpu() + examples)
        kinds += [kind_of(recipe, bool(corrupted)) for recipe, corrupted in zip(batch["recipe"], batch["corrupted"])]
        examples += len(batch["recipe"])
    model.train(was_training)
    if not scores:
        raise ValueError("there is no batch to evaluate on")
    score, label, of_example = torch.cat(scores), torch.cat(labels), torch.cat(of_example)

    lowest = torch.ones(examples).scatter_reduce(0, of_example, score, "amin", include_self=True)
    all_correct = torch.ones(examples).scatter_reduce(0, of_example, label.float(), "amin", include_self=True) > 0
    kind = [kinds[i] for i in of_example.tolist()]
    rejected = ~(score > threshold)

    def share(which: torch.Tensor) -> float:
        return float(rejected[which].float().mean()) if which.any() else float("nan")

    in_corrupted = ~all_correct[of_example]
    return {
        "examples": examples,
        "loss": loss / max(1, len(label)),
        "candidate": binary_metrics(score, label, threshold),
        "extension": binary_metrics(score[torch.cat(extensions)], label[torch.cat(extensions)], threshold),
        "example": binary_metrics(lowest, all_correct, threshold),
        "wrong_rejected_by_kind": {
            name: share(~label & torch.tensor([k == name for k in kind]))
            for name in sorted(set(kinds) - {"clean"})
        },
        "correct_rejected_in_clean": share(label & ~in_corrupted),
        "correct_rejected_in_corrupted": share(label & in_corrupted),
    }


def overfit(
    model: CandidateNet, batch: Mapping[str, Any], *, steps: int = 300, lr: float = 1e-3, device: torch.device | str = "cpu",
    log: Callable[[str], None] | None = None,
) -> list[dict[str, float]]:
    """Train ``model`` on the one ``batch`` for ``steps`` steps; the loss and the accuracy on it after each step.

    A chain that works drives the loss to zero and the accuracy to 1: the
    network has enough to tell this batch's correct candidates from its wrong
    ones. It says nothing about other examples.
    """
    model.to(device).train()
    batch = to_device(batch, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history = []
    for step in range(1, steps + 1):
        loss, prediction, labels = loss_of(model, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value, correct = loss.item(), ((prediction.logits > 0) == labels).float().mean().item()
        history.append({"step": step, "loss": value, "accuracy": correct})
        if log is not None and (step == 1 or step % max(1, steps // 10) == 0):
            log(f"step {step:4d}  loss {value:.5f}  accuracy {correct:.3f}")
    return history


def save(path: str | Path, model: CandidateNet, **more: Any) -> None:
    """Write the network and what is needed to rebuild it, with ``more`` (settings, measures) beside it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state": model.state_dict(), **more}, path)


def load(path: str | Path, device: torch.device | str = "cpu") -> tuple[CandidateNet, dict[str, Any]]:
    """The network of a file written by :func:`save`, and the rest of the file."""
    stored = torch.load(Path(path), map_location=device, weights_only=False)
    model = CandidateNet(**stored["config"]).to(device)
    model.load_state_dict(stored["state"])
    return model, {name: value for name, value in stored.items() if name != "state"}


def epochs_done(out_dir: str | Path) -> int:
    """The last epoch of which :func:`fit` wrote the network in ``out_dir``; 0 when it wrote none."""
    path = Path(out_dir) / "model.pt"
    return int(torch.load(path, map_location="cpu", weights_only=False).get("epoch", 0)) if path.exists() else 0


def fit(
    model: CandidateNet,
    train: Iterable[Mapping[str, Any]],
    evaluations: Mapping[str, Iterable[Mapping[str, Any]]],
    settings: TrainSettings = TrainSettings(),
    *,
    device: torch.device | str = "cpu",
    out_dir: str | Path | None = None,
    log: Callable[[str], None] | None = print,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Train ``model`` on the batches of ``train`` and evaluate it on each of ``evaluations``.

    Returns one record per epoch: the mean training loss, the time, and (every
    ``evaluate_every`` epochs and at the end) the measures of :func:`evaluate`
    by name. With ``out_dir``, the records are also written to
    ``history.jsonl`` and the network to ``model.pt`` after every epoch, and to
    ``best.pt`` when the loss of the evaluation ``settings.best_on`` is the
    lowest so far.

    With ``resume``, the run written in ``out_dir`` goes on after its last
    epoch written (see :func:`epochs_done`): ``model`` and the optimizer take
    the values of its ``model.pt``, and the records of its epochs come first in
    what is returned. ``train`` must then give the batches of the epoch that
    follows (:meth:`~.blocks.BlockLoader.skip`). A run that was never written
    starts at its first epoch.
    """
    torch.manual_seed(settings.seed)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    out_dir = None if out_dir is None else Path(out_dir)
    history, best, done = [], math.inf, 0
    if resume:
        if out_dir is None:
            raise ValueError("resume needs the out_dir of the run to go on with")
        done = epochs_done(out_dir)
    if done:
        stored = torch.load(out_dir / "model.pt", map_location=device, weights_only=False)
        if stored["config"] != model.config:
            raise ValueError(f"the network of {out_dir} is {stored['config']}, not {model.config}")
        model.load_state_dict(stored["state"])
        if "optimizer" in stored:  # a file of before the optimizer was written goes on with a new one
            optimizer.load_state_dict(stored["optimizer"])
        lines = (out_dir / "history.jsonl").read_text().splitlines()
        history = [record for record in map(json.loads, lines) if record["epoch"] <= done]  # not an epoch whose network was not written
        (out_dir / "history.jsonl").write_text("".join(json.dumps(record) + "\n" for record in history))
        best = min([record[settings.best_on]["loss"] for record in history if settings.best_on in record], default=math.inf)
        torch.manual_seed(settings.seed + done)
        if log is not None:
            log(f"going on after epoch {done} of {out_dir}" + ("" if "optimizer" in stored else " (with a new optimizer)"))
    elif out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "history.jsonl").write_text("")
    for epoch in range(done + 1, settings.epochs + 1):
        start, total, candidates = time.perf_counter(), 0.0, 0
        for number, batch in enumerate(train, start=1):
            batch = to_device(batch, device)
            loss, prediction, labels = loss_of(model, batch)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"the loss is {value} in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += value * len(labels)
            candidates += len(labels)
            if log is not None and settings.log_every and number % settings.log_every == 0:
                log(f"epoch {epoch:3d}  batch {number:4d}  train loss so far {total / max(1, candidates):.4f}  ({time.perf_counter() - start:.0f} s)")
        record: dict[str, Any] = {"epoch": epoch, "train_loss": total / max(1, candidates), "seconds": time.perf_counter() - start}
        if epoch % settings.evaluate_every == 0 or epoch == settings.epochs:
            for name, batches in evaluations.items():
                record[name] = evaluate(model, batches, device)
        history.append(record)
        if log is not None:
            parts = [f"epoch {epoch:3d}  train loss {record['train_loss']:.4f}"]
            parts += [
                f"{name}: loss {record[name]['loss']:.4f} auroc {record[name]['candidate']['auroc']:.3f}"
                + (f" (extension {record[name]['extension']['auroc']:.3f})" if model.config["every_square"] else "")
                for name in evaluations if name in record
            ]
            log("  ".join(parts) + f"  ({record['seconds']:.0f} s)")
        if out_dir is not None:
            with (out_dir / "history.jsonl").open("a") as file:
                file.write(json.dumps(record) + "\n")
            save(out_dir / "model.pt", model, settings=asdict(settings), epoch=epoch, record=record, optimizer=optimizer.state_dict())
            if settings.best_on in record and record[settings.best_on]["loss"] < best:
                best = record[settings.best_on]["loss"]
                save(out_dir / "best.pt", model, settings=asdict(settings), epoch=epoch, record=record)
    return history


def datasets_of(
    sources: Sequence[Source],
    held_out: str,
    settings: ExampleSettings = ExampleSettings(),
    *,
    length: int,
    evaluation_length: int,
    seed: int = 0,
    balance: str = "scroll",
    reuse: int = 1,
    places: int = 512,
    blocks_dir: str | Path | None = None,
    ahead: int = 0,
    points: Mapping[str, float] | None = None,
    opened: int = 4,
) -> dict[str, ExampleDataset]:
    """Three datasets from ``sources``, with the scroll ``held_out`` kept out of training.

    ``"train"``: ``length`` examples of the other scrolls; with ``reuse`` above
    1, a :class:`~.dataset.StreamDataset` with that ``reuse``, ``places``,
    ``blocks_dir`` and ``ahead``, whose passes of ``length`` examples never
    repeat. ``points`` gives the number of vertices of segments by name, where
    it is known, so that their surfaces are not read to count them, and
    ``opened`` is how many segments a process of the stream keeps open. ``"seen"``:
    ``evaluation_length`` other examples of those scrolls (other draws; they
    can show places that training examples show too). ``"held_out"``:
    ``evaluation_length`` examples of the scroll held out, which no training
    example shows.
    """
    seen, unseen = hold_out(sources, held_out)
    known = None if points is None or any(name_of(source) not in points for source in seen) else [points[name_of(source)] for source in seen]
    if reuse > 1:
        # A process of the stream opens a segment only to draw a new block. With several processes few are kept open, so
        # that each stays small in memory; one process alone can keep many, and not read a large surface again and again.
        train: ExampleDataset = StreamDataset(seen, settings, length=length, seed=seed, balance=balance, places=places, reuse=reuse,
                                              blocks_dir=blocks_dir, ahead=ahead, opened=opened, points=known)
    else:
        train = ExampleDataset(seen, settings, length=length, seed=seed, balance=balance, points=known)
    return {
        "train": train,
        "seen": ExampleDataset(seen, settings, length=evaluation_length, seed=seed + 1, balance=balance),
        "held_out": ExampleDataset(unseen, settings, length=evaluation_length, seed=seed + 2, balance=balance),
    }


SETS = ("train", "seen", "held_out")


def store_datasets(datasets: Mapping[str, ExampleDataset], folder: str | Path, *, num_workers: int = 0, dtype: str = "uint8",
                   log: Callable[[str], None] | None = None) -> dict[str, int]:
    """Write each dataset to its own folder under ``folder`` (see :func:`~.dataset.store_examples`); how many examples each got now."""
    from .dataset import store_examples

    return {name: store_examples(dataset, Path(folder) / name, num_workers=num_workers, dtype=dtype, log=log) for name, dataset in datasets.items()}


def stored_datasets(folder: str | Path, names: Sequence[str] = SETS) -> dict[str, StoredDataset]:
    """The datasets ``names`` that :func:`store_datasets` wrote to ``folder``."""
    return {name: StoredDataset(Path(folder) / name) for name in names}


def example_settings(image: str, anywhere: bool = False) -> ExampleSettings:
    """The settings of a run's examples: how the image is drawn, and with ``anywhere`` an extension inside the surface (see :func:`~.sample.draw_extension`)."""
    return ExampleSettings(image=image, extension={"anywhere": True} if anywhere else {})


def block_datasets(folder: str | Path, settings: ExampleSettings = ExampleSettings(), *, length: int, evaluation_length: int, seed: int = 0,
                   reuse: int = 32, offsets: Sequence[float] | None = None, blocks: int | None = None, stored: bool = False,
                   log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Three datasets from the blocks the ``blocks`` command stored in ``folder`` (see :class:`~.blocks.BlockDataset`).

    ``"train"``: passes of ``length`` examples that never repeat, ``reuse`` of
    them from each block in turn, from the first ``blocks`` stored training
    blocks (all of them if ``None``). ``"seen"`` and ``"held_out"``:
    ``evaluation_length`` examples each, the same ones at every evaluation,
    spread over all the blocks of the set. With ``stored``, the examples of
    the two evaluation sets are made once and written as files under
    ``folder/examples`` (rounded to uint8, see :func:`~.dataset.store_examples`),
    and read from there by this and every later run with the same settings: an
    evaluation then reads small files and not the blocks. The folder is named
    after the image, the layers, the length, the seed and, for an extension
    drawn anywhere, ``anywhere``; other settings are not in the name.
    """
    from .blocks import OFFSETS, BlockDataset, evaluation_reuse
    from .dataset import store_examples

    folder, offsets = Path(folder), OFFSETS if offsets is None else tuple(offsets)
    datasets: dict[str, Any] = {"train": BlockDataset(folder / "train", settings, length=length, seed=seed, reuse=reuse, offsets=offsets, blocks=blocks)}
    spacing = offsets[1] - offsets[0] if len(offsets) > 1 else 0.0
    kept = folder / "examples" / (f"{settings.image}_{len(offsets)}x{spacing:g}_{evaluation_length}_seed{seed}"
                                  + ("_anywhere" if settings.extension.get("anywhere") else ""))
    for number, name in enumerate(("seen", "held_out"), start=1):
        datasets[name] = BlockDataset(folder / name, settings, length=evaluation_length, seed=seed + number, offsets=offsets,
                                      reuse=evaluation_reuse(folder / name, evaluation_length))
        if stored:
            store_examples(datasets[name], kept / name, log=log)
            datasets[name] = StoredDataset(kept / name)
    return datasets


def load_run(out_dir: str | Path, *, device: torch.device | str = "cpu", checkpoint: str = "model.pt",
             **options: Any) -> tuple[CandidateNet, dict[str, Any], dict[str, Any]]:
    """The network of a ``train`` run, its three datasets as the run had them, and what the run wrote about itself.

    ``out_dir`` holds ``run.json`` and the network ``checkpoint`` (``model.pt``:
    the last epoch; ``best.pt``: see :class:`TrainSettings`). A run on stored
    examples reads them again from their folder; another one rebuilds its
    datasets, with ``options`` as fields of :class:`~.dataset.SegmentSource`
    (``cache_dir``, ``cache_max_bytes``, ...), and reads its evaluation sets
    from their folder if it had them stored. The record of the network's
    epoch is under ``"record"`` and that epoch under ``"epoch"``.
    """
    from .dataset import catalog_sources

    out_dir = Path(out_dir)
    described = json.loads((out_dir / "run.json").read_text())
    model, stored = load(out_dir / checkpoint, device)
    about = {**described, "checkpoint": checkpoint, "epoch": stored.get("epoch"), "record": stored.get("record")}
    if described.get("stored"):
        return model.eval(), stored_datasets(described["stored"]), about
    if described.get("blocks"):
        return model.eval(), block_datasets(
            described["blocks"], example_settings(described["image"], described.get("anywhere", False)), length=described["length"],
            evaluation_length=described["evaluation_length"], seed=described["seed"], reuse=described["reuse"],
            offsets=described["offsets"], blocks=described.get("train_blocks"), stored=True), about
    of_scroll: dict[str, list[str]] = {}
    for name in described["segments"]:  # "scroll/segment@volume"
        scroll, segment = name.split("@")[0].split("/")
        of_scroll.setdefault(scroll, []).append(segment)
    sources = catalog_sources(of_scroll, offsets=tuple(described["offsets"]), **options)
    datasets = datasets_of(
        sources, described["held_out"], ExampleSettings(image=described["image"]), length=described["length"],
        evaluation_length=described["evaluation_length"], seed=described["seed"], balance=described["balance"],
        reuse=described.get("reuse", 1), places=described.get("places", 512), points=described.get("points"),
    )
    if described.get("stored_evaluation"):
        datasets.update(stored_datasets(described["stored_evaluation"], ("seen", "held_out")))
    return model.eval(), datasets, about


def run(args) -> None:
    """The ``train`` command: see ``python -m vesuvius.surface_verifier train --help``."""
    from .dataset import Onward, catalog_sources, collate_examples, example_loader

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.anywhere and not args.blocks:
        raise SystemExit("--anywhere is for runs on stored blocks (--blocks)")
    if args.resume and not args.blocks:
        raise SystemExit("--resume is for runs on stored blocks (--blocks)")
    if args.stored:
        _run_stored(args, device)
        return
    if args.blocks:
        _run_blocks(args, device)
        return
    if not args.scrolls:
        raise SystemExit("--scrolls names the scrolls to draw examples from (or use --stored)")
    layers = max(1, args.layers) | 1  # an odd number: one layer is on the sheet
    offsets = tuple((index - layers // 2) * args.layer_spacing for index in range(layers))
    scrolls = list(dict.fromkeys(args.scrolls + ([args.held_out] if args.held_out else [])))
    sources = catalog_sources(
        scrolls, per_scroll=args.per_scroll, offsets=offsets, cache_dir=args.cache_dir, offline=args.offline, data_root=args.data_root,
        cache_max_bytes=None if args.cache_max_gb is None else int(args.cache_max_gb * (1 << 30)),
        memory_cache_bytes=int(args.memory_cache_gb * (1 << 30)),
    )
    settings = ExampleSettings(image=args.image)
    stored = stored_datasets(args.stored_evaluation, ("seen", "held_out")) if args.stored_evaluation else {}
    points: dict[str, float] = {}
    if stored:  # the segments that were kept when the evaluation sets were stored: the same check is not made twice
        if stored["held_out"].described["scrolls"] != [args.held_out] or args.held_out in stored["seen"].described["scrolls"]:
            raise SystemExit(f"{args.stored_evaluation} was not stored with --held_out {args.held_out}")
        kept = {name for dataset in stored.values() for name in dataset.described["segments"]}
        sources = [source for source in sources if source.ref.name in kept]
        points = dict(zip(stored["seen"].described["segments"], stored["seen"].described.get("points", ())))
    if args.check_segments:
        sources = usable(sources, settings, lambda line: print(line, flush=True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = CandidateNet(layers, width=args.width, every_square=args.every_square)
    described = {"scrolls": scrolls, "held_out": args.held_out, "segments": [source.ref.name for source in sources],
                 "image": args.image, "offsets": offsets, "seed": args.seed, "balance": args.balance, "model": model.config}
    print(f"{len(sources)} segments of {len(scrolls)} scrolls; image {args.image!r}, {layers} layers; device {device}", flush=True)

    if args.overfit:
        dataset = ExampleDataset(sources, settings, length=args.first + args.overfit, seed=args.seed, balance=args.balance)
        batch = collate_examples([dataset[index] for index in range(args.first, args.first + args.overfit)])
        labels = labels_of(model.prepared(batch))
        print(f"overfitting on {args.overfit} example(s) from index {args.first}: {len(labels)} candidates, "
              f"{int(labels.sum())} correct and {int((~labels).sum())} wrong; "
              f"image {tuple(batch['image'].shape)}", flush=True)
        history = overfit(model, batch, steps=args.steps, lr=args.lr, device=device, log=lambda line: print(line, flush=True))
        measures = evaluate(model, [batch], device)
        (out / "overfit.json").write_text(json.dumps({**described, "first": args.first, "examples": args.overfit,
                                                      "candidates": len(labels), "correct": int(labels.sum()), "wrong": int((~labels).sum()),
                                                      "history": history, "measures": measures}, indent=1))
        save(out / "model.pt", model, described=described)
        print(f"after {args.steps} steps: loss {measures['loss']:.5f}, accuracy {measures['candidate']['accuracy']:.3f}; wrote {out}", flush=True)
        return

    if not args.held_out:
        raise SystemExit("--held_out names the scroll to keep out of training (or use --overfit)")
    datasets: dict[str, Any] = datasets_of(sources, args.held_out, settings, length=args.length, evaluation_length=args.evaluation_length,
                                           seed=args.seed, balance=args.balance, reuse=args.reuse, places=args.places,
                                           blocks_dir=out / "blocks" if args.workers > 1 else None,  # shared by the worker processes
                                           ahead=args.ahead, points=points or None, opened=args.opened)
    if stored:
        datasets.update(stored)
        described["stored_evaluation"] = str(Path(args.stored_evaluation).resolve())
    # Only the training loader keeps its worker processes between epochs: three sets of them would hold three caches.
    loaders = {}
    for name, dataset in datasets.items():
        options: dict[str, Any] = {"persistent_workers": name == "train"} if args.workers else {}
        if isinstance(dataset, StreamDataset):
            options["sampler"] = Onward(len(dataset))  # every epoch takes the next examples: none comes twice
        elif name == "train":
            options.update(shuffle=True, generator=torch.Generator().manual_seed(args.seed))
        loaders[name] = example_loader(dataset, args.batch_size, num_workers=args.workers, **options)
    (out / "run.json").write_text(json.dumps({
        **described, "segments": [source.ref.name for source in sources], "length": args.length,
        "evaluation_length": len(datasets["seen"]), "reuse": args.reuse, "places": args.places, "points": points or None,
        "batch_size": args.batch_size, "epochs": args.epochs, "lr": args.lr}, indent=1))
    print(f"{len(sources)} segments; examples: {', '.join(f'{name} {len(dataset)}' for name, dataset in datasets.items())}"
          + (f"; every block of the training set is used for {args.reuse} examples, {args.places} blocks at a time" if args.reuse > 1 else ""), flush=True)
    train_settings = TrainSettings(epochs=args.epochs, lr=args.lr, evaluate_every=args.evaluate_every, seed=args.seed, log_every=args.log_every)
    fit(model, loaders["train"], {"seen": loaders["seen"], "held_out": loaders["held_out"]}, train_settings,
        device=device, out_dir=out, log=lambda line: print(line, flush=True))
    print(f"wrote {out}", flush=True)


def _run_blocks(args, device) -> None:
    """``train --blocks``: train on examples made from the blocks of a folder written by the ``blocks`` command."""
    from .blocks import BlockLoader
    from .dataset import example_loader

    layers = max(1, args.layers) | 1
    offsets = tuple((index - layers // 2) * args.layer_spacing for index in range(layers))
    reuse = args.reuse if args.reuse > 1 else 32
    datasets = block_datasets(args.blocks, example_settings(args.image, args.anywhere), length=args.length, evaluation_length=args.evaluation_length,
                              seed=args.seed, reuse=reuse, offsets=offsets, blocks=args.train_blocks, stored=True,
                              log=lambda line: print(line, flush=True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = CandidateNet(layers, width=args.width, every_square=args.every_square)
    about = {name: dataset.described for name, dataset in datasets.items()}
    described = {
        "blocks": str(Path(args.blocks).resolve()), "train_blocks": len(datasets["train"].places), "reuse": reuse, "mixed": args.mixed, "anywhere": args.anywhere,
        "scrolls": sorted({scroll for one in about.values() for scroll in one["scrolls"]}), "held_out": ", ".join(about["held_out"]["scrolls"]),
        "segments": sorted({name for one in about.values() for name in one["segments"]}),
        "image": args.image, "layers": layers, "offsets": offsets, "seed": args.seed, "balance": about["train"]["balance"], "model": model.config,
        "length": args.length, "evaluation_length": args.evaluation_length, "batch_size": args.batch_size, "epochs": args.epochs, "lr": args.lr,
    }
    (out / "run.json").write_text(json.dumps(described, indent=1))
    print(f"blocks of {args.blocks}: {len(datasets['train'].places)} to train on, {args.length} examples a pass, {reuse} from each block read, "
          f"{args.mixed} mixed; evaluation on {len(datasets['seen'])} and {len(datasets['held_out'])} stored examples; "
          f"image {args.image!r}, {layers} layers; device {device}", flush=True)
    loaders: dict[str, Any] = {"train": BlockLoader(datasets["train"], args.batch_size, num_workers=args.workers, mixed=args.mixed, seed=args.seed)}
    for name in ("seen", "held_out"):  # small files: two processes read them fast enough, and are gone after the evaluation
        workers = min(2, args.workers)
        loaders[name] = example_loader(datasets[name], args.batch_size, num_workers=workers, **({"persistent_workers": False} if workers else {}))
    settings = TrainSettings(epochs=args.epochs, lr=args.lr, evaluate_every=args.evaluate_every, seed=args.seed, log_every=args.log_every)
    if args.resume:
        loaders["train"].skip(epochs_done(out))  # the passes of the epochs already written are not given again
    fit(model, loaders["train"], {"seen": loaders["seen"], "held_out": loaders["held_out"]}, settings,
        device=device, out_dir=out, log=lambda line: print(line, flush=True), resume=args.resume)
    print(f"wrote {out}", flush=True)


def _run_stored(args, device) -> None:
    """``train --stored``: train on the examples of a folder written by the ``store`` command."""
    from .dataset import example_loader

    datasets = stored_datasets(args.stored)
    about = datasets["train"].described
    layers = int(datasets["train"][0]["image"].shape[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = CandidateNet(layers, width=args.width, every_square=args.every_square)
    scrolls = sorted({scroll for dataset in datasets.values() for scroll in dataset.described["scrolls"]})
    described = {
        "stored": str(Path(args.stored).resolve()), "scrolls": scrolls, "held_out": ", ".join(datasets["held_out"].described["scrolls"]),
        "segments": sorted({name for dataset in datasets.values() for name in dataset.described["segments"]}),
        "image": about["image"], "layers": layers, "offsets": about["offsets"], "seed": args.seed, "balance": about["balance"], "model": model.config,
        "length": len(datasets["train"]), "evaluation_length": len(datasets["seen"]), "batch_size": args.batch_size, "epochs": args.epochs, "lr": args.lr,
    }
    (out / "run.json").write_text(json.dumps(described, indent=1))
    print(f"stored examples of {args.stored}: {', '.join(f'{name} {len(dataset)}' for name, dataset in datasets.items())}; "
          f"image {about['image']!r}, {layers} layers; device {device}", flush=True)
    loaders = {
        name: example_loader(dataset, args.batch_size, num_workers=args.workers, shuffle=name == "train",
                             generator=torch.Generator().manual_seed(args.seed) if name == "train" else None,
                             **({"persistent_workers": name == "train"} if args.workers else {}))
        for name, dataset in datasets.items()
    }
    settings = TrainSettings(epochs=args.epochs, lr=args.lr, evaluate_every=args.evaluate_every, seed=args.seed, log_every=args.log_every)
    fit(model, loaders["train"], {"seen": loaders["seen"], "held_out": loaders["held_out"]}, settings,
        device=device, out_dir=out, log=lambda line: print(line, flush=True))
    print(f"wrote {out}", flush=True)


def usable(sources: Sequence[Source], settings: ExampleSettings, log: Callable[[str], None] | None = None) -> list[Source]:
    """The sources an example can be made from: each is tried once, and one that fails is left out with the reason logged."""
    kept = []
    for source in sources:
        dataset = ExampleDataset([source], settings, length=1)
        try:
            dataset.example(0)
            kept.append(source)
        except Exception as exc:  # a segment too small for a block, a surface or a volume that cannot be read...
            if log is not None:
                log(f"left out {getattr(getattr(source, 'ref', None), 'name', source)}: {type(exc).__name__}: {str(exc)[:200]}")
        if dataset._opened is not None:
            dataset._opened[1].items.clear()  # the surface it read is released now, not when the garbage collector next runs
    return kept


def run_blocks(args) -> None:
    """The ``blocks`` command: see ``python -m vesuvius.surface_verifier blocks --help``."""
    from .blocks import store_blocks
    from .dataset import StreamDataset, catalog_sources, hold_out, name_of

    def log(line: str) -> None:
        print(line, flush=True)

    scrolls = list(dict.fromkeys(args.scrolls + [args.held_out]))
    # No disk cache: every block is read from the scan once.
    sources = catalog_sources(scrolls, per_scroll=args.per_scroll, cache_dir=None, offline=False, data_root=args.data_root,
                              memory_cache_bytes=int(args.memory_cache_gb * (1 << 30)))
    points: dict[str, float] = {}
    if args.stored_evaluation:  # the segments kept when those sets were stored, and their numbers of vertices
        stored = stored_datasets(args.stored_evaluation, ("seen", "held_out"))
        for dataset in stored.values():
            points.update(zip(dataset.described["segments"], dataset.described.get("points", ())))
        kept = {name for dataset in stored.values() for name in dataset.described["segments"]}
        sources = [source for source in sources if source.ref.name in kept]
    seen, unseen = hold_out(sources, args.held_out)
    out = Path(args.out)
    log(f"{len(seen)} segments to train on, {len(unseen)} held out ({args.held_out}); writing blocks to {out}")
    start = time.perf_counter()
    # The evaluation blocks first: training can start on the training blocks stored so far.
    for name, part, seed, length in (("held_out", unseen, args.seed + 2, args.evaluation_length), ("seen", seen, args.seed + 1, args.evaluation_length),
                                     ("train", seen, args.seed, args.length)):
        if length < 1:
            continue
        known = [points[name_of(source)] for source in part] if all(name_of(source) in points for source in part) else None
        dataset = StreamDataset(part, ExampleSettings(), length=1, seed=seed, balance=args.balance, places=1, reuse=1, opened=args.opened, points=known)
        stored_now, skipped = store_blocks(dataset, out / name, length=length, num_workers=args.workers, threads=args.threads,
                                           reach=args.reach, max_empty=args.max_empty, log=log)
        log(f"{name}: {stored_now} blocks stored and {skipped} skipped as empty now, {time.perf_counter() - start:.0f} s since the start")


def run_store(args) -> None:
    """The ``store`` command: see ``python -m vesuvius.surface_verifier store --help``."""
    from .dataset import catalog_sources

    def log(line: str) -> None:
        print(line, flush=True)

    layers = max(1, args.layers) | 1
    offsets = tuple((index - layers // 2) * args.layer_spacing for index in range(layers))
    scrolls = list(dict.fromkeys(args.scrolls + [args.held_out]))
    # By default no disk cache: an example is read once, and not every folder can be shared by the worker processes.
    sources = catalog_sources(scrolls, per_scroll=args.per_scroll, offsets=offsets, cache_dir=args.cache_dir, offline=False,
                              cache_max_bytes=None if args.cache_max_gb is None else int(args.cache_max_gb * (1 << 30)),
                              data_root=args.data_root, memory_cache_bytes=int(args.memory_cache_gb * (1 << 30)))
    settings = ExampleSettings(image=args.image)
    points: dict[str, float] = {}
    if args.stored_evaluation:  # the segments kept when the evaluation sets were stored: the same check is not made twice
        stored = stored_datasets(args.stored_evaluation, ("seen", "held_out"))
        if stored["held_out"].described["scrolls"] != [args.held_out] or args.held_out in stored["seen"].described["scrolls"]:
            raise SystemExit(f"{args.stored_evaluation} was not stored with --held_out {args.held_out}")
        kept = {name for dataset in stored.values() for name in dataset.described["segments"]}
        sources = [source for source in sources if source.ref.name in kept]
        points = dict(zip(stored["seen"].described["segments"], stored["seen"].described.get("points", ())))
    else:
        log(f"trying {len(sources)} segments of {len(scrolls)} scrolls")
        sources = usable(sources, settings, log)
    datasets = datasets_of(sources, args.held_out, settings, length=max(1, args.length), evaluation_length=args.evaluation_length,
                           seed=args.seed, balance=args.balance, reuse=args.reuse, places=args.places, ahead=args.ahead,
                           points=points or None, opened=args.opened)
    if args.length < 1:
        del datasets["train"]  # only the two evaluation sets, for a run that makes its training examples itself
    if args.stored_evaluation:
        datasets = {"train": datasets["train"]}  # the two evaluation sets are stored already
    log(f"{len(sources)} segments kept; writing {', '.join(f'{name} {len(dataset)}' for name, dataset in datasets.items())} examples to {args.out}")
    start = time.perf_counter()
    written = store_datasets(datasets, args.out, num_workers=args.workers, dtype=args.dtype, log=log)
    log(f"wrote {sum(written.values())} examples in {time.perf_counter() - start:.0f} s to {args.out}")
