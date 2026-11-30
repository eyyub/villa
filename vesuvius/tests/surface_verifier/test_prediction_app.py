"""The predictions page: examples of a run's datasets with the network's score for every candidate."""

from __future__ import annotations

import base64
import json
import threading
import urllib.request

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from vesuvius.surface_verifier.corruption_app import NO_RUN, CorruptionApp, serve  # noqa: E402
from vesuvius.surface_verifier.model import CandidateNet, labels_of  # noqa: E402
from vesuvius.surface_verifier.prediction_app import PredictionApp  # noqa: E402
from vesuvius.surface_verifier.train import datasets_of, fit, load_run, overfit, TrainSettings  # noqa: E402
from vesuvius.surface_verifier.dataset import collate_examples, example_loader  # noqa: E402
from vesuvius.surface_verifier.examples import ExampleSettings  # noqa: E402

from .test_dataset import CELLS, RolledSource  # noqa: E402
from .test_examples import RadiusAsCT, rolled_sheet  # noqa: E402


@pytest.fixture(scope="module")
def app():
    sources = [RolledSource(name="a1", scroll="A"), RolledSource(name="c1", scroll="C")]
    datasets = datasets_of(sources, "C", CELLS, length=8, evaluation_length=4, seed=0)
    torch.manual_seed(0)
    model = CandidateNet(3, width=8, features=16)
    overfit(model, collate_examples([datasets["train"][i] for i in (2, 5)]), steps=120, lr=3e-3)  # one corrupted, one clean
    return PredictionApp(model, datasets, described={"run": "runs/x", "held_out": "C", "scrolls": ["A", "C"], "epoch": 3})


def test_examples_come_with_one_score_and_one_label_per_candidate(app):
    run = app.run()
    assert [(s["name"], s["length"]) for s in run["sets"]] == [("train", 8), ("seen", 4), ("held_out", 4)]
    assert run["image"] == "cells" and run["described"]["held_out"] == "C" and all(s["about"] for s in run["sets"])

    out = app.predictions({"set": "train", "first": 2, "count": 4})
    assert out["set"] == "train" and out["length"] == 8 and out["layers"] == 3 and out["next"] == 6
    assert [e["index"] for e in out["examples"]] == [2, 3, 4, 5]
    dataset = app.datasets["train"]
    for shown in out["examples"]:
        item = dataset[shown["index"]]
        batch = collate_examples([item])
        assert shown["shape"] == [96, 96] and shown["scroll"] == "A" and shown["segment"] == "a1"
        cell = np.frombuffer(base64.b64decode(shown["cell"]), dtype="<i4").reshape(96, 96)
        candidate = np.frombuffer(base64.b64decode(shown["candidate"]), dtype=np.uint8).reshape(96, 96).astype(bool)
        assert np.array_equal(cell, item["cell"].numpy()) and np.array_equal(candidate, item["candidate"].numpy())
        assert len(base64.b64decode(shown["layer"])) == 96 * 96
        # One entry per candidate the image shows, with the label of the dataset and the score of the network.
        assert [c["cell"] for c in shown["candidates"]] == sorted(set(cell[candidate].tolist()))
        assert [c["correct"] for c in shown["candidates"]] == labels_of(batch).tolist()
        scores = app.model(batch).probability().tolist()
        assert [c["score"] for c in shown["candidates"]] == pytest.approx(scores, abs=1e-5)
        assert shown["corrupted"] == (not all(c["correct"] for c in shown["candidates"]))
        origin = item["origin"].tolist()
        assert all(c["row"] >= origin[0] and c["col"] >= origin[1] for c in shown["candidates"])
    # The two examples the network was fitted on are scored as they are labelled.
    fitted = {e["index"]: e for e in out["examples"] if e["index"] in (2, 5)}
    assert fitted[2]["kind"] != "clean" and fitted[5]["kind"] == "clean"
    assert all((c["score"] > 0.5) == c["correct"] for e in fitted.values() for c in e["candidates"])
    assert out["measures"]["count"] == sum(len(e["candidates"]) for e in out["examples"]) and 0 <= out["measures"]["auroc"] <= 1
    json.dumps(out)  # everything can be sent

    # Another layer is another picture of the same examples and scores.
    other = app.predictions({"set": "train", "first": 2, "count": 4, "layer": 0})
    assert other["examples"][0]["layer"] != out["examples"][0]["layer"] and other["examples"][0]["candidates"] == out["examples"][0]["candidates"]


def test_examples_can_be_chosen_by_kind_and_bad_requests_are_reported(app):
    corrupted = app.predictions({"set": "train", "only": "corrupted", "count": 3})
    assert corrupted["examples"] and all(e["corrupted"] for e in corrupted["examples"])
    clean = app.predictions({"set": "train", "only": "clean", "count": 3})
    assert clean["examples"] and not any(e["corrupted"] for e in clean["examples"])
    assert {e["index"] for e in corrupted["examples"]}.isdisjoint(e["index"] for e in clean["examples"])
    held = app.predictions({"set": "held_out", "count": 48})
    assert len(held["examples"]) == 4 and {e["scroll"] for e in held["examples"]} == {"C"} and held["next"] == 4
    assert app.predictions({})["set"] == "train"
    # What the page sends first: nothing chosen yet. The middle layer is shown.
    first = app.predictions({"set": None, "first": 0, "count": 2, "only": "all", "layer": None})
    assert first["examples"][0]["layer"] == app.predictions({"count": 2, "layer": 1})["examples"][0]["layer"]
    assert "error" in app.predictions({"count": "many"})
    assert "set must be one of" in app.predictions({"set": "test"})["error"]
    assert "only must be one of" in app.predictions({"only": "wrong"})["error"]


def test_a_newer_request_of_the_same_page_replaces_the_one_being_answered(app, monkeypatch):
    inside, go_on, answers = threading.Event(), threading.Event(), {}
    score = app._score

    def slow(name, index):  # the first request waits inside its first example
        if not inside.is_set():
            inside.set()
            assert go_on.wait(30)
        return score(name, index)

    monkeypatch.setattr(app, "_score", slow)
    ask = lambda key, request: answers.__setitem__(key, app.predictions(request))  # noqa: E731
    old = threading.Thread(target=ask, args=("old", {"client": "page", "set": "train", "first": 6, "count": 2}))
    old.start()
    assert inside.wait(30)
    number = app._newest["page"]
    new = threading.Thread(target=ask, args=("new", {"client": "page", "set": "seen", "count": 2}))
    other = threading.Thread(target=ask, args=("other", {"client": "another page", "set": "held_out", "count": 1}))
    new.start(), other.start()
    while app._newest["page"] == number or "another page" not in app._newest:  # until both have asked: they wait for their turn
        pass
    go_on.set()
    for thread in (old, new, other):
        thread.join(60)
    # The old request stopped at its next example; the new one and the other page's are answered whole.
    assert answers["old"] == {"replaced": True}
    assert answers["new"]["set"] == "seen" and len(answers["new"]["examples"]) == 2
    assert answers["other"]["set"] == "held_out" and len(answers["other"]["examples"]) == 1
    # A request that names no client is never replaced.
    assert len(app.predictions({"set": "seen", "count": 2})["examples"]) == 2


def test_a_judge_scores_the_candidates_of_a_sample_as_the_network_scores_its_example(app, tmp_path):
    from vesuvius.surface_verifier.dataset import item_of
    from vesuvius.surface_verifier.examples import example_of
    from vesuvius.surface_verifier.judge import Judge
    from vesuvius.surface_verifier.sample import Sample, extension_masks
    from vesuvius.surface_verifier.train import save

    judge = Judge(app.model, CELLS, (-2.0, 0.0, 2.0))
    sheet = rolled_sheet(2 * judge.half(20.0) + 1, 2 * judge.half(20.0) + 1)
    current, extension = extension_masks(torch.tensor(sheet.valid), torch.Generator().manual_seed(0), side="right", width=2)
    sample = Sample.from_patch(sheet, current, extension)
    scores = judge(sample, RadiusAsCT())
    # One probability per candidate the image shows, the one the network gives the example made of the sample.
    example = example_of(sample, RadiusAsCT(), CELLS)
    batch = collate_examples([item_of(0, example, "")])
    cols = sample.wrong.shape[1]
    assert sorted(row * cols + col for row, col in scores) == sorted(example.labels())
    assert all(sample.candidates()[row, col] for row, col in scores)
    assert list(scores.values()) == pytest.approx(app.model(batch).probability().tolist(), abs=1e-6)
    # A sample whose image shows no candidate has no answer, and a run's folder gives the same judge.
    far = Sample.from_patch(sheet, *extension_masks(torch.tensor(sheet.valid), torch.Generator().manual_seed(0), side="right", start=13, width=1))
    assert judge(far, RadiusAsCT()) == {}
    save(tmp_path / "model.pt", app.model)
    (tmp_path / "run.json").write_text(json.dumps({"image": "cells", "offsets": [-2.0, 0.0, 2.0]}))
    of_run = Judge.from_run(tmp_path, device="cpu")  # with the settings of a run: those of ``train``
    assert of_run.offsets == (-2.0, 0.0, 2.0) and of_run.settings == ExampleSettings()
    assert of_run(sample, RadiusAsCT()) == pytest.approx(Judge(app.model, ExampleSettings(), (-2.0, 0.0, 2.0))(sample, RadiusAsCT()))
    with pytest.raises(ValueError, match="layers"):
        Judge(app.model, CELLS, (0.0,))


def test_the_site_serves_the_predictions_page(app):
    corruptions = CorruptionApp(rolled_sheet(60, 60), lambda offsets: RadiusAsCT(), name="rolled")

    def get(server, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}") as answer:
            return answer.read()

    def post(server, path, body):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}", data=json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(request) as answer:
            return json.loads(answer.read())

    for predictions in (app, None):
        server = serve(corruptions, port=0, predictions=predictions)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert b"Predictions of the network" in get(server, "/predictions") and b'href="/predictions"' in get(server, "/")
            run = json.loads(get(server, "/api/run"))
            out = post(server, "/api/predictions", {"set": "seen", "count": 2})
            if predictions is None:
                assert run == {"error": NO_RUN} and out == {"error": NO_RUN}
            else:
                assert run["sets"][1]["name"] == "seen" and [e["index"] for e in out["examples"]] == [0, 1]
        finally:
            server.shutdown()
            server.server_close()


def test_a_run_is_loaded_back_with_its_datasets(tmp_path, monkeypatch):
    from vesuvius.surface_verifier import dataset as dataset_module
    from vesuvius.surface_verifier.__main__ import build_parser

    sources = [RolledSource(name="A/a1@v", scroll="A"), RolledSource(name="C/c1@v", scroll="C")]
    settings = ExampleSettings(image="cells")  # a run makes its examples with the default settings of its image
    datasets = datasets_of(sources, "C", settings, length=4, evaluation_length=2, seed=7)
    torch.manual_seed(0)
    model = CandidateNet(3, width=8, features=16)
    fit(model, example_loader(datasets["train"], 4), {}, TrainSettings(epochs=1), out_dir=tmp_path, log=None)
    (tmp_path / "run.json").write_text(json.dumps({
        "scrolls": ["A", "C"], "held_out": "C", "segments": ["A/a1@v", "C/c1@v"], "image": "cells", "offsets": [-2.0, 0.0, 2.0],
        "seed": 7, "balance": "scroll", "length": 4, "evaluation_length": 2,
    }))
    asked = {}

    def fake_sources(scrolls, **options):
        asked.update(scrolls=scrolls, **options)
        return sources

    monkeypatch.setattr(dataset_module, "catalog_sources", fake_sources)
    again, rebuilt, described = load_run(tmp_path, cache_dir="cache")
    assert asked == {"scrolls": {"A": ["a1"], "C": ["c1"]}, "offsets": (-2.0, 0.0, 2.0), "cache_dir": "cache"}
    assert described["epoch"] == 1 and described["held_out"] == "C" and not again.training
    assert {name: len(d) for name, d in rebuilt.items()} == {"train": 4, "seen": 2, "held_out": 2}
    assert torch.equal(rebuilt["train"][1]["image"], datasets["train"][1]["image"])  # the same examples as the run's
    batch = collate_examples([datasets["held_out"][0]])
    assert torch.allclose(again(batch).logits, model.eval()(batch).logits)

    args = build_parser().parse_args(["corrupt", "--scroll", "A", "--segment", "a1", "--run", "runs/x"])
    assert args.run == "runs/x"
