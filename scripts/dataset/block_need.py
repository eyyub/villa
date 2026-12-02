"""Geometry only, no scan read: how many scan voxels does a block need so that every example of it can be made offline?
block_need.py <blocks> <examples per block>"""
import json, sys, time, collections
from pathlib import Path
import numpy as np, torch
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out, name_of
from vesuvius.surface_verifier import examples as E

def bricks(points, size, reach):
    """The set of bricks of ``size`` voxels touched by cubes of half-side ``reach`` around ``points`` (n, 3)."""
    found = set()
    for dx in (-reach, 0, reach):
        for dy in (-reach, 0, reach):
            for dz in (-reach, 0, reach):
                found.update(map(tuple, np.unique(np.floor((points + (dx, dy, dz)) / size).astype(np.int64), axis=0)))
    return found

if __name__ == "__main__":
    nblocks, per = int(sys.argv[1]), int(sys.argv[2])
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=100, offsets=offsets,
                              data_root="/mnt/d/projects/scroll-fitting/villa/local/mirror", memory_cache_bytes=32 << 20)
    stored = json.loads(Path("../local/surface_verifier/stored/eval_cells/seen/stored.json").read_text())
    points = dict(zip(stored["segments"], stored["points"]))
    seen, _ = hold_out(sources, "PHerc0814"); seen = [s for s in seen if name_of(s) in points]
    REACH = (16, 24, 32, 48, 64)
    need = {r: {"c128": [], "b64": [], "b32": []} for r in REACH}
    covered = {(image, r): [] for image in ("cells", "scale") for r in REACH}
    shape, steps, moved = [], [], []
    settings = {image: E.ExampleSettings(image=image) for image in ("cells", "scale")}
    d = StreamDataset(seen, settings["cells"], length=10**7, seed=0, places=1, reuse=16, opened=32, points=[points[name_of(s)] for s in seen])
    t = time.perf_counter()
    for place in range(500000, 500000 + nblocks):
        which, block = d.block(place)
        pts = block.xyz[block.valid].astype(np.float64)
        shape.append(block.shape)
        sets = {}
        for r in REACH:
            sets[r] = {size: bricks(pts, size, r) for size in (128, 64, 32)}
            need[r]["c128"].append(len(sets[r][128])); need[r]["b64"].append(len(sets[r][64])); need[r]["b32"].append(len(sets[r][32]))
        for k in range(per):
            g = torch.Generator().manual_seed(1000 * place + k)
            s = settings["cells"]
            corrupted = float(torch.rand((), generator=g)) < s.corrupted_share
            try:
                sample = E.draw_sample(block, g, **s.extension)
                if corrupted: sample = s.corruption(sample, g)
                for change in s.augmentations: sample = change(sample, g)
            except (E.CannotApply, ValueError):
                continue
            for image in ("cells", "scale"):
                drawn = (E._on_the_grid if image == "cells" else E._to_scale)(sample, settings[image])
                if drawn is None: continue
                p, origin, corner, step = drawn
                if image == "cells": steps.append(step)
                xyz, nrm = np.asarray(p.xyz, np.float64)[p.valid], np.asarray(p.normals, np.float64)[p.valid]
                ends = np.concatenate([xyz + 16.0 * nrm, xyz - 16.0 * nrm, xyz])
                used = set(map(tuple, np.unique(np.floor(ends / 32).astype(np.int64), axis=0)))
                for r in REACH: covered[(image, r)].append(used <= sets[r][32])
    print("%d blocks, %.0f s; block shape (vertices) %s; cells-way step min/median/max %.2f %.2f %.2f" % (nblocks, time.perf_counter() - t, collections.Counter(shape).most_common(2), min(steps), float(np.median(steps)), max(steps)))
    print("reach | 128-chunks to download (median, p90) = MB raw | stored as 64-bricks MB raw (median, p90) | as 32-bricks MB raw | examples fully inside: way C, way A")
    for r in REACH:
        c, b64, b32 = (np.array(need[r][k]) for k in ("c128", "b64", "b32"))
        print("%5d | %3.0f %3.0f = %4.0f MB | %5.1f %5.1f | %5.1f %5.1f | %5.1f%% %5.1f%%  (n=%d)" % (r, np.median(c), np.percentile(c, 90), np.median(c) * 2.0, np.median(b64) * 0.25, np.percentile(b64, 90) * 0.25,
              np.median(b32) / 32.0, np.percentile(b32, 90) / 32.0, 100 * np.mean(covered[("cells", r)]), 100 * np.mean(covered[("scale", r)]), len(covered[("cells", r)])))
