"""Reading speed and contents of a folder of stored examples: read_stored.py <folder of one set> [workers]"""
import collections, sys, time
from vesuvius.surface_verifier.dataset import StoredDataset, example_loader
from vesuvius.surface_verifier.model import candidates_of, labels_of

if __name__ == "__main__":
    d = StoredDataset(sys.argv[1]); workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    loader = example_loader(d, 16, num_workers=workers)
    for _ in loader: pass
    t = time.perf_counter(); n = 0; scrolls = collections.Counter(); segs = set(); cands = correct = corrupted = 0
    for b in loader:
        n += len(b["index"]); scrolls.update(b["scroll"]); segs.update(b["segment"])
        labels = labels_of(b, candidates_of(b["cell"], b["candidate"])); cands += len(labels); correct += int(labels.sum()); corrupted += int(b["corrupted"].sum())
    print("%d examples, reading with %d workers: %.0f examples/s" % (n, workers, n / (time.perf_counter() - t)))
    print("examples per scroll", dict(sorted(scrolls.items()))); print(len(segs), "segments drawn of", len(d.described["segments"]))
    print("corrupted examples %d (%.0f%%); candidates %d, wrong %.0f%%" % (corrupted, 100 * corrupted / n, cands, 100 * (1 - correct / cands)))
