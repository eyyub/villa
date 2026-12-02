"""How much traced surface the catalog holds, as windows that do not overlap: count_windows.py <scroll ids...>"""
import sys, collections, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from vesuvius.surface_verifier import dataset as ds

SQUARES = (6, 12, 24, 48)   # window side in table squares (way C shows 12)
VOXELS = (256, 512, 1024)   # window side in voxels (way A shows 256)

def measure(source):
    try:
        surface = ds.tifxyz.read(ds.localize(source.ref.surface_location, source.data_root))
        valid = np.asarray(surface.valid)
        step = 1.0 / float(surface.scale[0])
        whole = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]   # squares with four points
        out = {"points": int(valid.sum()), "squares": int(whole.sum()), "step": step, "shape": valid.shape}
        for n in SQUARES:   # windows of n x n squares on a fixed grid, all of whose squares exist / at least half
            r, c = (whole.shape[0] // n) * n, (whole.shape[1] // n) * n
            share = whole[:r, :c].reshape(r // n, n, c // n, n).mean(axis=(1, 3)) if r and c else np.zeros((0, 0))
            out[f"full{n}"], out[f"half{n}"] = int((share == 1).sum()), int((share >= 0.5).sum())
        return out
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:100]}"

if __name__ == "__main__":
    sources = ds.catalog_sources(sys.argv[1:], per_scroll=None, cache_dir=None)
    with ThreadPoolExecutor(8) as pool: found = list(pool.map(measure, sources))
    per = collections.defaultdict(list)
    for source, m in zip(sources, found):
        if isinstance(m, str): print("failed", source.ref.name, m)
        else: per[source.scroll].append(m)
    total = collections.Counter()
    print("scroll        segs  points(M)  step      area by voxels: " + "  ".join(f"{v}^2" for v in VOXELS) + "   | windows of n x n squares, >= half filled: " + "  ".join(str(n) for n in SQUARES) + "   | all filled: " + "  ".join(str(n) for n in SQUARES))
    for scroll, ms in per.items():
        row = collections.Counter()
        for m in ms:
            row["points"] += m["points"]; row["squares"] += m["squares"]
            for v in VOXELS: row[f"v{v}"] += m["squares"] * m["step"] ** 2 / v ** 2
            for n in SQUARES: row[f"half{n}"] += m[f"half{n}"]; row[f"full{n}"] += m[f"full{n}"]
        steps = sorted({round(m["step"], 1) for m in ms})
        print(f"{scroll:12s} {len(ms):4d} {row['points']/1e6:9.2f}  {str(steps):9s} " + "  ".join(f"{row[f'v{v}']:9.0f}" for v in VOXELS) + "   | " + "  ".join(f"{row[f'half{n}']:8d}" for n in SQUARES) + "   | " + "  ".join(f"{row[f'full{n}']:8d}" for n in SQUARES))
        total.update(row); total["segments"] += len(ms)
    print(f"{'ALL':12s} {total['segments']:4d} {total['points']/1e6:9.2f}  {'':9s} " + "  ".join(f"{total[f'v{v}']:9.0f}" for v in VOXELS) + "   | " + "  ".join(f"{total[f'half{n}']:8d}" for n in SQUARES) + "   | " + "  ".join(f"{total[f'full{n}']:8d}" for n in SQUARES))
    json.dump({s: ms for s, ms in per.items()}, open("../local/surface_verifier/dataset/count_windows.json", "w"))
