"""Can several workers share a capped scan cache in RAM? shm_cache.py <examples> <workers> <cap GiB>"""
import sys, time, subprocess
from vesuvius.surface_verifier.dataset import ExampleDataset, catalog_sources, example_loader
from vesuvius.surface_verifier.examples import ExampleSettings

if __name__ == "__main__":
    n, workers, cap = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    offsets = tuple(float(i - 16) for i in range(33))
    sources = catalog_sources(["PHerc0172", "PHercParis4", "PHerc0139"], per_scroll=2, offsets=offsets, cache_dir="/dev/shm/surface_verifier_cache",
                              cache_max_bytes=int(cap * (1 << 30)), memory_cache_bytes=128 << 20)
    d = ExampleDataset(sources, ExampleSettings(image="cells"), length=n, seed=77)
    loader = example_loader(d, 16, num_workers=workers)
    for label in ("first pass (downloads)", "second pass (from the cache)"):
        t = time.perf_counter(); k = sum(len(b["index"]) for b in loader)
        print("%s: %d examples, %.2f examples/s; cache %s" % (label, k, k / (time.perf_counter() - t),
              subprocess.run("du -sh /dev/shm/surface_verifier_cache | cut -f1", shell=True, capture_output=True, text=True).stdout.strip()), flush=True)
