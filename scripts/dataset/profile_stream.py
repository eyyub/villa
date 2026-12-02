"""Where the time of a streamed example goes, in one process: profile_stream.py <examples> <opened>"""
import cProfile, pstats, sys, time, io
from vesuvius.surface_verifier.dataset import StreamDataset, catalog_sources, hold_out
from vesuvius.surface_verifier.examples import ExampleSettings

if __name__ == "__main__":
    n, opened = int(sys.argv[1]), int(sys.argv[2])
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=4, offsets=offsets,
                              cache_dir="/dev/shm/surface_verifier_cache", cache_max_bytes=12 << 30, memory_cache_bytes=128 << 20)
    seen, _ = hold_out(sources, "PHerc0814")
    d = StreamDataset(seen, ExampleSettings(image="cells"), length=2048, seed=0, places=512, reuse=32, opened=opened)
    first = 512 * 40  # blocks the running trial has not reached: the first pass downloads them
    t = time.perf_counter(); [d[first + i] for i in range(n)]; print("first pass (downloads, opens segments): %.2f examples/s" % (n / (time.perf_counter() - t)), flush=True)
    profile = cProfile.Profile(); t = time.perf_counter(); profile.enable()
    for i in range(n): d[first + i]
    profile.disable(); print("second pass (chunks in the cache): %.2f examples/s" % (n / (time.perf_counter() - t)))
    out = io.StringIO(); pstats.Stats(profile, stream=out).sort_stats("cumulative").print_stats(28); print("\n".join(line[:170] for line in out.getvalue().splitlines()[4:]))
