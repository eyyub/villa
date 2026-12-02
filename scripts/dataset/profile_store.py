"""Where the time of the store job goes, one process, no threads: profile_store.py <first example> <examples>"""
import cProfile, pstats, sys, time, io, json, tempfile
from pathlib import Path
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out, name_of, _write_item
from vesuvius.surface_verifier.examples import ExampleSettings

if __name__ == "__main__":
    first, n = int(sys.argv[1]), int(sys.argv[2])
    cache = "/mnt/d/projects/scroll-fitting/villa/local/cache/vesuvius/surface_verifier_training"
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=100, offsets=offsets,
                              cache_dir=cache, cache_max_bytes=100 << 30, memory_cache_bytes=256 << 20)
    stored = json.loads(Path("../local/surface_verifier/stored/eval_cells/seen/stored.json").read_text())
    points = dict(zip(stored["segments"], stored["points"]))
    seen, _ = hold_out(sources, "PHerc0814"); seen = [s for s in seen if name_of(s) in set(stored["segments"])]
    d = StreamDataset(seen, ExampleSettings(image="cells"), length=300000, seed=0, places=1, reuse=16, opened=96, points=[points[name_of(s)] for s in seen])
    d.retries = 0
    out = Path(tempfile.mkdtemp(dir="/mnt/d/projects/scroll-fitting/villa/local/surface_verifier/dataset"))
    profile = cProfile.Profile(); t = time.perf_counter(); profile.enable()
    for i in range(first, first + n): _write_item(out / f"{i:07d}.npz", d[i], "uint8")
    profile.disable(); took = time.perf_counter() - t
    print("\n=== examples %d..%d (blocks %d..%d): %.1f s, %.2f examples/s, %d segments open" % (first, first + n - 1, d.place_of(first), d.place_of(first + n - 1), took, n / took, len(d._open().items)), flush=True)
    s = io.StringIO(); pstats.Stats(profile, stream=s).sort_stats("cumulative").print_stats(26)
    print("\n".join(line[:140].replace("/mnt/d/projects/scroll-fitting/villa/", "") for line in s.getvalue().splitlines()[4:]), flush=True)
    import shutil; shutil.rmtree(out)
