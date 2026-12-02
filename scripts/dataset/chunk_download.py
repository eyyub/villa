"""How long does downloading the scan chunks of one block take, as plain files? chunk_download.py <blocks>"""
import json, sys, time, subprocess, shutil, tempfile, urllib.request
from pathlib import Path
import numpy as np
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out, name_of
from vesuvius.surface_verifier.data import OPEN_DATA_HTTP_ROOT
from vesuvius.surface_verifier import examples as E

if __name__ == "__main__":
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=100, offsets=offsets,
                              data_root="/mnt/d/projects/scroll-fitting/villa/local/mirror", memory_cache_bytes=32 << 20)
    stored = json.loads(Path("../local/surface_verifier/stored/eval_cells/seen/stored.json").read_text())
    points = dict(zip(stored["segments"], stored["points"]))
    seen, _ = hold_out(sources, "PHerc0814"); seen = [s for s in seen if name_of(s) in points]
    d = StreamDataset(seen, E.ExampleSettings(image="cells"), length=10**7, seed=0, places=1, reuse=16, opened=32, points=[points[name_of(s)] for s in seen])
    out = Path(tempfile.mkdtemp(dir="/mnt/d/projects/scroll-fitting/villa/local/surface_verifier/dataset"))
    done = set()
    for place in range(500000, 500000 + int(sys.argv[1])):
        which, block = d.block(place)
        source = seen[which]
        if source.scroll in done: continue
        done.add(source.scroll)
        root = source.ref.volume_location.rstrip("/")
        meta = json.loads(urllib.request.urlopen(urllib.request.Request(root + "/0/.zarray", headers={"User-Agent": "curl"}), timeout=30).read())
        sep = meta.get("dimension_separator", ".")
        pts = block.xyz[block.valid].astype(np.float64)[:, ::-1]  # z, y, x
        chunks = set()
        for dz in (-32, 0, 32):
            for dy in (-32, 0, 32):
                for dx in (-32, 0, 32):
                    chunks.update(map(tuple, np.unique(np.floor((pts + (dz, dy, dx)) / 128).astype(np.int64), axis=0)))
        names = [sep.join(map(str, c)) for c in sorted(chunks)]
        dest = out / source.scroll
        listing = out / "list.txt"; listing.write_text("".join('url = "%s/0/%s"\noutput = "%s/%s"\n' % (root, n, dest, n.replace("/", ".")) for n in names))
        t = time.perf_counter()
        subprocess.run(["curl", "-s", "-f", "--parallel", "--parallel-max", "32", "--create-dirs", "-K", str(listing)], capture_output=True)
        took = time.perf_counter() - t
        got = [f.stat().st_size for f in dest.rglob("*") if f.is_file()] if dest.exists() else []
        print("%-12s compressor %-5s | %d chunks asked, %d exist | %.0f MB | %.1f s | %.1f MB/s" % (source.scroll, (meta.get("compressor") or {}).get("cname", "none"), len(names), len(got), sum(got) / 2**20, took, sum(got) / 2**20 / took), flush=True)
    shutil.rmtree(out)
