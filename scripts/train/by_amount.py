"""AUROC per kind of corruption and per size of it, on the candidates: by_amount.py <examples folder> <checkpoint> [device]

For each kind, the wrong candidates of the examples whose corruption has a size in a range are
compared with all correct candidates of the two sets."""
import sys
import torch
from vesuvius.surface_verifier.dataset import StoredDataset, example_loader
from vesuvius.surface_verifier.metrics import binary_metrics
from vesuvius.surface_verifier.train import kind_of, load, loss_of, to_device

SIZE = {"Hinge": "angle", "Shift": "distance", "Stretch": "amount"}
RANGES = {"Hinge": (5, 10, 15, 20, 25, 31), "Shift": (4, 6, 8, 10, 12.01), "Stretch": (0.1, 0.15, 0.2, 0.25, 0.301)}

if __name__ == "__main__":
    folder, checkpoint = sys.argv[1], sys.argv[2]
    device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    torch.set_num_threads(4)
    model, stored = load(checkpoint)
    model.to(device).eval()
    print("parameters of the network: %d" % sum(p.numel() for p in model.parameters()), model.config, flush=True)
    for name in ("held_out", "seen"):
        scores, labels, kinds, sizes = [], [], [], []
        with torch.no_grad():
            for batch in example_loader(StoredDataset(f"{folder}/{name}"), 16, num_workers=2, persistent_workers=False):
                batch = to_device(batch, device)
                _, prediction, label = loss_of(model, model.prepared(batch))
                of_example = []
                for recipe, corrupted in zip(batch["recipe"], batch["corrupted"]):
                    kind = kind_of(recipe, bool(corrupted))
                    size = next((abs(values[SIZE[step]]) for step, values in recipe if step == kind), 0.0) if kind in SIZE else 0.0
                    of_example.append((kind, float(size)))
                for i in prediction.candidates.example.tolist():
                    kinds.append(of_example[i][0]); sizes.append(of_example[i][1])
                scores.append(prediction.probability().cpu()); labels.append(label.cpu())
        score, label, size = torch.cat(scores), torch.cat(labels), torch.tensor(sizes)
        print("%s (epoch %s) on %s: %d candidates, %d correct; AUROC %.3f" % (
            checkpoint.split("train/")[-1], stored.get("epoch"), name, len(label), int(label.sum()), binary_metrics(score, label, 0.5)["auroc"]))
        print("  correct candidates: mean probability %.3f, %.3f of them above 0.5" % (float(score[label].mean()), float((score[label] > 0.5).float().mean())))
        seen_kinds = torch.tensor([k in ("Hinge", "Shift") for k in kinds])
        which = label | (~label & seen_kinds)
        print("  AUROC without the wrong candidates of Stretch: %.3f" % binary_metrics(score[which], label[which], 0.5)["auroc"])
        for kind, edges in RANGES.items():
            of_kind = ~label & torch.tensor([k == kind for k in kinds])
            for low, high in zip(edges[:-1], edges[1:]):
                wrong = of_kind & (size >= low) & (size < high)
                if wrong.sum() < 30:
                    continue
                which = wrong | label
                print("  %-8s %s %5.2f to %5.2f: %5d wrong candidates, mean probability %.3f, rejected at 0.5 %.2f, AUROC %.3f" % (
                    kind, SIZE[kind], low, high, int(wrong.sum()), float(score[wrong].mean()), float((score[wrong] <= 0.5).float().mean()),
                    binary_metrics(score[which], label[which], 0.5)["auroc"]), flush=True)
