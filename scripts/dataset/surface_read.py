"""How long does reading one surface take: through the D: cache, and from a plain local copy? surface_read.py"""
import json, time, collections, subprocess, sys
from pathlib import Path
from vc_reader import tifxyz
from vesuvius.surface_verifier.dataset import catalog_sources, name_of
from vesuvius.surface_verifier.data import _volume_options, OPEN_DATA_HTTP_ROOT, OPEN_DATA_S3_ROOT

if __name__ == "__main__":
    cache = "/mnt/d/projects/scroll-fitting/villa/local/cache/vesuvius/surface_verifier_training"
    mirror = Path("/mnt/d/projects/scroll-fitting/villa/local/mirror")
    stored = json.loads(Path("../local/surface_verifier/stored/eval_cells/seen/stored.json").read_text())
    points = dict(zip(stored["segments"], stored["points"]))
    sources = [s for s in catalog_sources(["PHercParis4", "PHerc0172", "PHerc0139", "PHerc1667", "PHerc1447", "PHerc0814"], per_scroll=100)]
    print("prefixes:", collections.Counter(s.ref.surface_location.split("/")[2] for s in sources), "http root", OPEN_DATA_HTTP_ROOT, "s3 root", OPEN_DATA_S3_ROOT)
    known = sorted((points[name_of(s)], s) for s in sources if name_of(s) in points)
    options = _volume_options(cache, 64 << 20, False, 100 << 30, None)
    for count, s in (known[len(known) // 2], known[int(len(known) * 0.9)]):
        loc = s.ref.surface_location
        key = next(loc[len(p):] for p in (OPEN_DATA_HTTP_ROOT, OPEN_DATA_S3_ROOT) if loc.startswith(p))
        local = mirror / key
        t = time.perf_counter(); a = tifxyz.read(loc, **options); through_cache = time.perf_counter() - t
        t = time.perf_counter(); a = tifxyz.read(loc, **options); again = time.perf_counter() - t
        if not local.exists():
            local.mkdir(parents=True)
            t = time.perf_counter()
            subprocess.run(["rclone", "copy", ":s3,provider=AWS,region=us-east-1:vesuvius-challenge-open-data/" + key, str(local), "--s3-no-check-bucket", "--transfers", "8"], check=True)
            print("   downloaded in %.1f s: %s" % (time.perf_counter() - t, sorted((f.name, f.stat().st_size >> 20) for f in local.iterdir())))
        t = time.perf_counter(); b = tifxyz.read(str(local)); plain = time.perf_counter() - t
        t = time.perf_counter(); b = tifxyz.read(str(local)); plain2 = time.perf_counter() - t
        print("%s %.1f M points: through the D: cache %.1f s, again %.1f s | plain local copy %.1f s, again %.1f s" % (name_of(s), count / 1e6, through_cache, again, plain, plain2), flush=True)
