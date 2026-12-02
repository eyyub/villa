"""Per kind of corruption, on the squares of the extension: per_kind.py <examples folder> <checkpoint> ..."""
import sys
import torch
from vesuvius.surface_verifier.dataset import StoredDataset, example_loader
from vesuvius.surface_verifier.metrics import binary_metrics
from vesuvius.surface_verifier.train import kind_of, load, loss_of, to_device

if __name__ == "__main__":
    folder, checkpoints = sys.argv[1], sys.argv[2:]
    for checkpoint in checkpoints:
        model, stored = load(checkpoint)
        model.to("cuda").eval()
        for name in ("seen", "held_out"):
            scores, labels, extensions, kinds = [], [], [], []
            with torch.no_grad():
                for batch in example_loader(StoredDataset(f"{folder}/{name}"), 16, num_workers=2, persistent_workers=False):
                    batch = to_device(batch, "cuda")
                    judged = model.prepared(batch)
                    _, prediction, label = loss_of(model, judged)
                    extension = torch.zeros(len(label), dtype=torch.bool, device=label.device)
                    extension[prediction.candidates.of_pixel[batch["candidate"][judged["candidate"]]]] = True
                    of_example = [kind_of(r, bool(c)) for r, c in zip(batch["recipe"], batch["corrupted"])]
                    kinds += [of_example[i] for i in prediction.candidates.example.tolist()]
                    scores.append(prediction.probability().cpu()); labels.append(label.cpu()); extensions.append(extension.cpu())
            score, label, extension = torch.cat(scores), torch.cat(labels), torch.cat(extensions)
            print("%s (epoch %s) on %s" % (checkpoint.split("train/")[-1], stored.get("epoch"), name))
            correct = extension & label
            print("  mean probability: current segment %s, extension correct %.3f (in clean examples %.3f)" % (
                "%.3f" % float(score[~extension].mean()) if (~extension).any() else "-", float(score[correct].mean()),
                float(score[correct & torch.tensor([k == "clean" for k in kinds])].mean())))
            for kind in sorted(set(kinds) - {"clean"}):
                wrong = extension & ~label & torch.tensor([k == kind for k in kinds])
                same = correct & torch.tensor([k == kind for k in kinds])
                which = wrong | correct
                inside = wrong | same
                print("  %-8s wrong squares %5d, mean probability %.3f, AUROC against all correct squares of the extension %.3f, against the correct ones of the same examples %s" % (
                    kind, int(wrong.sum()), float(score[wrong].mean()), binary_metrics(score[which], label[which], 0.5)["auroc"],
                    "%.3f (%d)" % (binary_metrics(score[inside], label[inside], 0.5)["auroc"], int(same.sum())) if same.any() else "-"), flush=True)
