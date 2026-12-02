"""How fast does the reader give the box of one block, with a small and a large memory cache? voxels_speed.py <cache MB> <threads or 0>"""
import json, sys, time
from pathlib import Path
import numpy as np
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out, name_of
from vesuvius.surface_verifier.blocks import bricks_around, BRICK
from vesuvius.surface_verifier import examples as E

if __name__ == "__main__":
    mb, threads = int(sys.argv[1]), int(sys.argv[2])
    sources = catalog_sources(["PHerc0139", "PHerc0814"], per_scroll=100, data_root="/mnt/d/projects/scroll-fitting/villa/local/mirror", memory_cache_bytes=mb << 20,
                              **({"threads": threads} if threads else {}))
    _, unseen = hold_out(sources, "PHerc0814")
    d = StreamDataset(unseen, E.ExampleSettings(), length=1, seed=999 + mb + threads, places=1, reuse=1, opened=4)
    for place in range(4):
        which, block = d.block(place); source = unseen[which]
        index = bricks_around(block, BRICK, source.scan_shape()); low, high = index.min(0) * BRICK, np.minimum((index.max(0) + 1) * BRICK, source.scan_shape())
        t = time.perf_counter(); box = source.voxels(low.tolist(), high.tolist()); took = time.perf_counter() - t
        print("cache %d MB, threads %s: box %s = %.0f MB in %.1f s = %.1f MB/s" % (mb, threads or "default", box.shape, box.size / 2**20, took, box.size / 2**20 / took), flush=True)
