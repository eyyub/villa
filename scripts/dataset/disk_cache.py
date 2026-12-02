"""Is the scan cache slower on D: (9p) than on WSL's own disk (ext4)? disk_cache.py <cache folder> <examples> <workers>"""
import sys, time, subprocess
from vesuvius.surface_verifier.dataset import ExampleDataset, catalog_sources, example_loader
from vesuvius.surface_verifier.examples import ExampleSettings

if __name__ == "__main__":
    folder, n, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    repeat = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHerc0172", "PHercParis4", "PHerc0139"], per_scroll=2, offsets=offsets, cache_dir=folder,
                              cache_max_bytes=1 << 30, memory_cache_bytes=32 << 20)
    d = ExampleDataset(sources, ExampleSettings(image="cells"), length=n, seed=77)
    d.retries = 0
    loader = example_loader(d, 8, num_workers=workers, sampler=[i % n for i in range(n * repeat)])
    for label in ("pass 1", "pass 2", "pass 3"):
        t = time.perf_counter()
        try: k = sum(len(b["index"]) for b in loader)
        except Exception as error: print("%s FAILED: %s: %s" % (label, type(error).__name__, str(error)[:300]), flush=True); break
        print("%s | %s | workers %d | %d examples | %.2f examples/s | cache %s" % (folder[:12], label, workers, k, k / (time.perf_counter() - t),
              subprocess.run(["du", "-sh", folder], capture_output=True, text=True).stdout.split("\t")[0]), flush=True)
