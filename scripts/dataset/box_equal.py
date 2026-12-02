"""Does an image sampled from a stored box of voxels equal the image the renderer reads from the scan? box_equal.py <blocks>"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from vc_reader.resident import sample_array
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out, name_of
from vesuvius.surface_verifier import examples as E

class Box:
    """Reads layers at points from a box of voxels held in memory (NaN where the box holds nothing)."""
    def __init__(self, values, origin_zyx, offsets, shift=0.0):
        self.values, self.origin, self.offsets, self.shift = values, np.asarray(origin_zyx, np.float32), np.asarray(offsets, np.float32), shift
    def render_points(self, xyz, normals, *, step=1.0):
        xyz = np.asarray(xyz, np.float32); valid = np.isfinite(xyz).all(axis=-1)
        p = np.where(valid[..., None], xyz, 0.0); n = np.where(valid[..., None], np.asarray(normals, np.float32), 0.0)
        at = (p[None] + self.offsets[:, None, None, None] * n[None])[..., ::-1] - self.origin + self.shift
        out = sample_array(self.values, np.ascontiguousarray(at, dtype=np.float32), order=1, boundary="constant", fill=float("nan"))
        return np.where(valid[None], out, np.float32(np.nan))

if __name__ == "__main__":
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=100, offsets=offsets,
                              data_root="/mnt/d/projects/scroll-fitting/villa/local/mirror", memory_cache_bytes=256 << 20)
    stored = json.loads(Path("../local/surface_verifier/stored/eval_cells/seen/stored.json").read_text()); points = dict(zip(stored["segments"], stored["points"]))
    seen, _ = hold_out(sources, "PHerc0814"); seen = [s for s in seen if name_of(s) in points]
    settings = {image: E.ExampleSettings(image=image) for image in ("cells", "scale")}
    d = StreamDataset(seen, settings["cells"], length=10**7, seed=0, places=1, reuse=16, opened=8, points=[points[name_of(s)] for s in seen])
    for place in range(500000, 500000 + int(sys.argv[1])):
        which, block = d.block(place); source = seen[which]; real = source.renderer(); level = source._volume().level(0)
        pts = block.xyz[block.valid][:, ::-1]
        lo = np.maximum(np.floor(pts.min(0)).astype(int) - 40, 0); hi = np.minimum(np.ceil(pts.max(0)).astype(int) + 41, level.shape)
        t = time.perf_counter(); box = np.asarray(level[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32); read = time.perf_counter() - t
        print("%s block %d: box %s = %.0f MB as stored, read in %.1f s" % (source.scroll, place, box.shape, box.size / 2**20, read), flush=True)
        for k in range(3):
            g = torch.Generator().manual_seed(77 * place + k); s = settings["cells"]
            corrupted = float(torch.rand((), generator=g)) < s.corrupted_share
            try:
                sample = E.draw_sample(block, g, **s.extension)
                if corrupted: sample = s.corruption(sample, g)
                for change in s.augmentations: sample = change(sample, g)
            except (E.CannotApply, ValueError): continue
            for image in ("cells", "scale"):
                a = E.example_of(sample, real, settings[image])
                if a is None: continue
                line = "   example %d way %s (%s): " % (k, "C" if image == "cells" else "A", "wrong" if corrupted else "correct")
                for shift in (0.0, 0.5, -0.5):
                    t = time.perf_counter(); b = E.example_of(sample, Box(box, lo, offsets, shift), settings[image]); took = time.perf_counter() - t
                    x, y = a.image.numpy(), b.image.numpy()
                    line += "shift %+.1f: largest difference %.3f, mean %.4f (%.2f s) | " % (shift, float(np.abs(x - y).max()), float(np.abs(x - y).mean()), took)
                print(line + "values 0..%.0f" % float(x.max()), flush=True)
