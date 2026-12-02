"""Evaluate networks of several runs on the same stored evaluation examples: cross_evaluate.py <examples folder> <run/checkpoint> ..."""
import sys
import torch
from vesuvius.surface_verifier.dataset import StoredDataset, example_loader
from vesuvius.surface_verifier.train import evaluate, load

if __name__ == "__main__":
    folder, checkpoints = sys.argv[1], sys.argv[2:]
    for checkpoint in checkpoints:
        model, stored = load(checkpoint)
        model.to("cuda").eval()
        for name in ("seen", "held_out"):
            measures = evaluate(model, example_loader(StoredDataset(f"{folder}/{name}"), 16, num_workers=2, persistent_workers=False), "cuda")
            kinds = {kind: round(value, 2) for kind, value in measures["wrong_rejected_by_kind"].items()}
            print("%s (epoch %s) on %s: loss %.4f, AUROC per candidate %.3f, per example %.3f, wrong rejected %s, correct rejected in clean %.2f" % (
                checkpoint.split("train/")[-1], stored.get("epoch"), name, measures["loss"], measures["candidate"]["auroc"], measures["example"]["auroc"], kinds,
                measures["correct_rejected_in_clean"]), flush=True)
