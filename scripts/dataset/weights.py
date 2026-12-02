"""Valid table points per segment and per scroll: weights.py <per_scroll> <scroll ids...>"""
import sys, collections
from concurrent.futures import ThreadPoolExecutor
from vesuvius.surface_verifier.dataset import catalog_sources

if __name__ == "__main__":
    sources = catalog_sources(sys.argv[2:], per_scroll=int(sys.argv[1]), cache_dir=None)
    def weight(source):
        try: return source.weight()
        except Exception as exc: return f"{type(exc).__name__}: {str(exc)[:80]}"
    with ThreadPoolExecutor(8) as pool: weights = list(pool.map(weight, sources))
    per = collections.defaultdict(list)
    for source, w in zip(sources, weights):
        if isinstance(w, str): print("failed", source.scroll, source.ref.name, w)
        else: per[source.scroll].append(int(w))
    for scroll, ws in per.items():
        ws.sort(); print(f"{scroll:12s} {len(ws):3d} segments  points: total {sum(ws)/1e6:8.2f} M  smallest {ws[0]/1e6:.3f} M  median {ws[len(ws)//2]/1e6:.3f} M  largest {ws[-1]/1e6:.2f} M")
