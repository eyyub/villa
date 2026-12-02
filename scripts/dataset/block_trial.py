"""Store a few real blocks and make examples from them: size, time, equality with the renderer. block_trial.py <blocks> <workers>"""
import json, sys, time, shutil
from pathlib import Path
import numpy as np, torch
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out, name_of, example_loader, Onward
from vesuvius.surface_verifier.blocks import store_blocks, BlockDataset, read_block, _file_of
from vesuvius.surface_verifier import examples as E

if __name__ == "__main__":
    n, workers = int(sys.argv[1]), int(sys.argv[2])
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=100, offsets=offsets,
                              data_root="/mnt/d/projects/scroll-fitting/villa/local/mirror", memory_cache_bytes=64 << 20)
    stored = json.loads(Path("../local/surface_verifier/stored/eval_cells/seen/stored.json").read_text()); points = dict(zip(stored["segments"], stored["points"]))
    seen, _ = hold_out(sources, "PHerc0814"); seen = [s for s in seen if name_of(s) in points]
    d = StreamDataset(seen, E.ExampleSettings(), length=1, seed=12345, places=1, reuse=1, opened=4, points=[points[name_of(s)] for s in seen])
    folder = Path("/mnt/d/projects/scroll-fitting/villa/local/surface_verifier/blocks_trial")
    t = time.perf_counter(); kept, skipped = store_blocks(d, folder, length=n, num_workers=workers, log=print); took = time.perf_counter() - t
    files = sorted(folder.glob("*.npz")); sizes = np.array([f.stat().st_size for f in files]) / 2**20
    print("stored %d, skipped %d as empty, in %.0f s with %d workers (%.1f s per block); file MB: mean %.1f, min %.1f, max %.1f" % (kept, skipped, took, workers, took / max(kept + skipped, 1), sizes.mean(), sizes.min(), sizes.max()), flush=True)
    # equality with the segment's own renderer, on the first three blocks
    by_name = {name_of(s): s for s in seen}
    for f in files[:3]:
        t = time.perf_counter(); block, scan, scroll = read_block(f, offsets); load = time.perf_counter() - t
        with np.load(f) as z: segment, nbricks = str(z["segment"]), len(z["index"])
        real = by_name[segment].renderer(); worst = 0.0; made = 0
        for k in range(4):
            for image in ("cells", "scale"):
                s = E.ExampleSettings(image=image); g = lambda: torch.Generator().manual_seed(k)
                try: a = E.make_example([block], [scan], g(), s, blocks=lambda number: (0, block))
                except RuntimeError: continue
                if scan.missing: continue
                b = E.make_example([block], [real], g(), s, blocks=lambda number: (0, block))
                worst = max(worst, float((a.image - b.image).abs().max())); made += 1
        print("  %s %s: %d bricks, read in %.2f s, box %s; %d examples compared with the renderer, largest difference %.4f" % (scroll, f.name, nbricks, load, scan.values.shape, made, worst), flush=True)
    for image in ("cells", "scale"):
        data = BlockDataset(folder, E.ExampleSettings(image=image), length=64 * max(workers, 1), seed=1, reuse=8)
        loader = example_loader(data, 16, num_workers=workers, sampler=Onward(len(data)))
        t = time.perf_counter(); k = sum(len(b["index"]) for b in loader); took = time.perf_counter() - t
        t = time.perf_counter(); k = sum(len(b["index"]) for b in loader); took2 = time.perf_counter() - t
        print("way %s: %d examples from stored blocks, %d workers: %.1f examples/s (first pass), %.1f (second pass)" % ("C" if image == "cells" else "A", k, workers, k / took, k / took2), flush=True)
