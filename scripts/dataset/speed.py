"""Examples per second from the torch dataset on a real segment, for several numbers of worker processes.

    python speed.py [length] [image]     (run from vesuvius/ with its .venv; image is cells or scale)
"""
import sys, time
import torch
from vesuvius.surface_verifier import find_segment
from vesuvius.surface_verifier.__main__ import default_cache_dir
from vesuvius.surface_verifier.dataset import ExampleDataset, SegmentSource, example_loader
from vesuvius.surface_verifier.examples import ExampleSettings

length = int(sys.argv[1]) if len(sys.argv) > 1 else 96
image = sys.argv[2] if len(sys.argv) > 2 else "cells"
offsets = tuple(float(v) for v in range(-16, 17))
source = SegmentSource(find_segment("PHerc0172", "20250917143559"), offsets=offsets, cache_dir=str(default_cache_dir()))
dataset = ExampleDataset([source], ExampleSettings(image=image), length=length, seed=0)

def run(workers, batch=16, epochs=3):
    """Examples per second over whole passes of the dataset, after one pass that starts the workers and opens the segment."""
    loader = example_loader(dataset, batch, num_workers=workers)
    rates, first = [], None
    for epoch in range(epochs + 1):
        start, count = time.perf_counter(), 0
        for b in loader:
            first = first if first is not None else b
            count += len(b["index"])
        if epoch:
            rates.append(count / (time.perf_counter() - start))
    return rates, first

if __name__ == "__main__":  # worker processes import this file
    rates, first = run(8, epochs=0)  # brings the scan chunks of these places to the disk cache
    print("batch:", {k: (tuple(v.shape), str(v.dtype)) for k, v in first.items() if isinstance(v, torch.Tensor)})
    print("image values: min %.0f max %.0f, corrupted in first batch: %d of %d" % (first["image"].min(), first["image"].max(), first["corrupted"].sum(), len(first["corrupted"])))
    check = None
    for workers in (0, 2, 4, 8, 16):
        rates, first = run(workers)
        check = first if check is None else check
        same = all(torch.equal(first[k], check[k]) for k in first if isinstance(first[k], torch.Tensor))
        print(f"{image}, 33 layers, {workers:2d} workers: median {sorted(rates)[1]:6.1f} examples/s (passes: {', '.join(f'{r:.1f}' for r in rates)}); first batch identical to 0 workers: {same}")
