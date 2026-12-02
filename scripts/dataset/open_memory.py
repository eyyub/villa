"""RAM taken by opening the largest segment of a scroll and drawing a block from it: open_memory.py <scroll>"""
import resource, sys, time, os
import torch
from vesuvius.surface_verifier.dataset import catalog_sources
from vesuvius.surface_verifier.examples import ExampleSettings, block_half, draw_block

def rss():
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

if __name__ == "__main__":
    cache = "/mnt/d/projects/scroll-fitting/villa/local/cache/vesuvius/surface_verifier_training"
    sources = catalog_sources([sys.argv[1]], per_scroll=None, cache_dir=cache, cache_max_bytes=20 << 30, memory_cache_bytes=128 << 20)
    import json
    counts = json.load(open("../local/surface_verifier/dataset/count_windows.json"))[sys.argv[1]]
    which = max(range(len(sources)), key=lambda i: counts[i]["points"])
    print("before: %.2f GB" % rss(), sources[which].ref.name, counts[which]["points"] / 1e6, "M points", flush=True)
    t = time.perf_counter(); patch, renderer = sources[which].open()
    print("opened in %.1f s: now %.2f GB, peak %.2f GB" % (time.perf_counter() - t, rss(), peak()), flush=True)
    settings = ExampleSettings(image="cells"); g = torch.Generator().manual_seed(0)
    t = time.perf_counter(); block = draw_block(patch, g, half=block_half(settings, 1.0 / patch.scale[0]))
    print("block drawn in %.2f s: now %.2f GB, peak %.2f GB" % (time.perf_counter() - t, rss(), peak()), flush=True)
    t = time.perf_counter(); block = draw_block(patch, g, half=block_half(settings, 1.0 / patch.scale[0]))
    print("second block in %.2f s: peak %.2f GB" % (time.perf_counter() - t, peak()))
