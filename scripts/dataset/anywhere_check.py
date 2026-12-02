"""Examples with the extension anywhere, from stored blocks: counts per example and where the wrong squares lie."""
import sys, time
import torch
from vesuvius.surface_verifier.train import block_datasets, example_settings

folder, count = sys.argv[1], int(sys.argv[2])
for anywhere in (False, True):
    dataset = block_datasets(folder, example_settings("cells", anywhere), length=64, evaluation_length=512)["held_out"]
    known = candidate = wrong = corrupted = 0
    where = torch.zeros(12, 12)
    begin = time.time()
    for index in range(count):
        item = dataset[index * (len(dataset) // count)]
        known += int(item["cell_known"].sum()); candidate += int(item["cell_candidate"].sum()); wrong += int(item["cell_wrong"].sum())
        corrupted += bool(item["corrupted"]); where += item["cell_wrong"].float()
    print("anywhere=%s: %d examples in %.0f s, %d corrupted; per example %.1f squares with a surface, %.1f candidates, %.1f wrong" % (
        anywhere, count, time.time() - begin, corrupted, known / count, candidate / count, wrong / count))
    print("  wrong squares by distance from the image's edge (0 = outer ring of squares ... 5 = the middle four):",
          [int(sum(where[r, c] for r in range(12) for c in range(12) if min(r, c, 11 - r, 11 - c) == ring)) for ring in range(6)])
