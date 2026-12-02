"""Where the time of the real run's data process goes, in one process without threads: profile_real.py <examples>"""
import cProfile, pstats, sys, time, io, json
from pathlib import Path
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out, name_of
from vesuvius.surface_verifier.examples import ExampleSettings

def show(profile, rows=22):
    out = io.StringIO(); pstats.Stats(profile, stream=out).sort_stats("cumulative").print_stats(rows)
    print("\n".join(line[:150].replace("/mnt/d/projects/scroll-fitting/villa/", "") for line in out.getvalue().splitlines()[4:]), flush=True)

if __name__ == "__main__":
    n = int(sys.argv[1])
    cache = "/mnt/d/projects/scroll-fitting/villa/local/cache/vesuvius/surface_verifier_training"
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=100, offsets=offsets,
                              cache_dir=cache, cache_max_bytes=20 << 30, memory_cache_bytes=256 << 20)
    stored = json.loads(Path("../local/surface_verifier/stored/eval_cells/seen/stored.json").read_text())
    points = dict(zip(stored["segments"], stored["points"]))
    seen, _ = hold_out(sources, "PHerc0814")
    d = StreamDataset(seen, ExampleSettings(image="cells"), length=10000, seed=0, places=512, reuse=32, opened=64, points=[points[name_of(s)] for s in seen])
    d.retries = 0
    for label, first in (("NEW BLOCKS (as in warm-up): examples 0..%d" % (n - 1), 0), ("BLOCKS IN MEMORY: the same blocks again, examples 512..%d" % (511 + n), 512)):
        profile = cProfile.Profile(); t = time.perf_counter(); profile.enable()
        places = {d.place_of(first + i) for i in range(n)}
        for i in range(n): d[first + i]
        profile.disable(); took = time.perf_counter() - t
        print("\n=== %s: %.1f s, %.2f examples/s, %d blocks, %d segments open" % (label, took, n / took, len(places), len(d._open().items)), flush=True)
        show(profile)
