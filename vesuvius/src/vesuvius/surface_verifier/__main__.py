"""Command line: list segments, render flattened CT layers, open the viewer, or try corruptions.

    python -m vesuvius.surface_verifier list --scroll PHerc0172
    python -m vesuvius.surface_verifier info --scroll PHerc0172 --segment 20250917143559
    python -m vesuvius.surface_verifier render --scroll PHerc0172 --segment 20250917143559 \\
        --region 6000,6000,512,512 --offsets=-8:8:2 --out renders/
    python -m vesuvius.surface_verifier view --scroll PHerc0172 --segment 20250917143559 --offsets=-8:8:2
        (napari; install the 'gui' extra)
    python -m vesuvius.surface_verifier corrupt --scroll PHerc0172 --segment 20250917143559
        (a local web page; install the 'models' extra)

A segment is selected from the Open Data catalog (``--scroll``/``--segment``,
optionally ``--volume``) or by paths (``--surface`` and ``--volume-path``).
Remote data streams chunk by chunk; ``--cache-dir`` keeps fetched chunks on disk,
``--offline`` reads only that cache, and ``--data-root`` reads a local mirror of
the Open Data bucket wherever a mirrored path exists. ``view`` and ``corrupt`` keep a disk cache
by default (``~/.cache/vesuvius/surface_verifier``, 20 GB at most), so places seen
before open at once. Offsets that start with ``-`` need ``=`` (``--offsets=-8:8:2``).
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

from vesuvius.utils.cli import HyphenUnderscoreParser

from .data import Region, SegmentData, find_segment, list_segments, open_local_segment, open_segment
from .render import DisplayWindow, Renderer, RenderSettings, output_shape, parse_offsets

DEFAULT_MAX_PIXELS = 64 << 20  # per layer, for `render`
VIEW_OFFSETS = "-32:32:1"  # `view`: enough depth for the 3D slab to show the neighbouring sheets
VIEW_CACHE_GB = 20.0


def default_cache_dir() -> Path:
    """The viewer's disk cache: ``$XDG_CACHE_HOME`` (or ``~/.cache``) ``/vesuvius/surface_verifier``."""
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "vesuvius" / "surface_verifier"


def _add_selection(parser) -> None:
    # Options go on the parser itself: HyphenUnderscoreParser derives the --a-b/--a_b
    # aliases in its own add_argument, which argument groups bypass.
    parser.add_argument("--scroll", help="catalog scroll id, e.g. PHerc0172")
    parser.add_argument("--segment", help="catalog segment id")
    parser.add_argument("--volume", help="catalog volume id (default: first registered volume)")
    parser.add_argument("--surface", help="tifxyz directory (path or URL), instead of --scroll/--segment")
    parser.add_argument("--volume_path", help="OME-Zarr volume (path or URL) for --surface")
    parser.add_argument("--data_root", help="local mirror of the Open Data bucket")
    parser.add_argument("--cache_dir", help="disk cache for remote chunks")
    parser.add_argument("--cache_max_gb", type=float, help="cap of the disk cache (GiB); oldest chunks go first")
    parser.add_argument("--offline", action="store_true", help="read remote data from --cache_dir only")
    parser.add_argument("--memory_cache_gb", type=float, default=2.0, help="in-memory chunk cache (GiB)")


def _add_rendering(parser) -> None:
    parser.add_argument("--region", type=Region.parse, help="row,col,height,width in full-resolution pixels")
    parser.add_argument("--offsets", type=parse_offsets, default=(0.0,),
                        help="normal offsets in voxels: 'start:stop:step' or 'a,b,c' (default 0)")
    parser.add_argument("--level", type=int, help="pyramid level (default: chosen from --step)")
    parser.add_argument("--interpolation", choices=("bicubic", "linear"), default="bicubic")


def _open(args, *, threads: int | None = None) -> SegmentData:
    options = dict(
        cache_dir=args.cache_dir,
        memory_cache_bytes=int(args.memory_cache_gb * (1 << 30)),
        offline=args.offline,
        cache_max_bytes=None if args.cache_max_gb is None else int(args.cache_max_gb * (1 << 30)),
        threads=threads,
    )
    if args.surface:
        if not args.volume_path:
            raise SystemExit("--surface needs --volume_path")
        return open_local_segment(args.surface, args.volume_path, **options)
    if not (args.scroll and args.segment):
        raise SystemExit("select a segment with --scroll and --segment, or --surface and --volume_path")
    catalog = None
    if args.offline:
        from vc_reader import load

        catalog = load(max_age=float("inf"))  # the disk copy, however old
    ref = find_segment(args.scroll, args.segment, args.volume, catalog=catalog)
    return open_segment(ref, data_root=args.data_root, **options)


def _settings(args) -> RenderSettings:
    level = None if args.command == "view" else args.level  # the viewer picks per its chosen level
    return RenderSettings(offsets=tuple(args.offsets), level=level, interpolation=args.interpolation)


def cmd_list(args) -> None:
    for row in list_segments(args.scroll):
        print(f"{row['segment_id']}\t{','.join(row['volume_ids']) or '-'}")


def cmd_info(args) -> None:
    with _open(args) as segment:
        surface = segment.surface
        valid = np.asarray(surface.valid)
        info = {
            "segment": segment.ref.name,
            "surface": segment.ref.surface_location,
            "volume": segment.ref.volume_location,
            "spacing_um": segment.ref.spacing_um,
            "stored_shape": list(surface.shape),
            "scale": list(surface.scale),
            "full_shape": list(segment.full_shape),
            "valid_fraction": float(valid.mean()),
            "valid_region": list(segment.valid_bounding_region().bounds),
            "xyz_bounds": list(surface.bounds()),
            "volume_levels": [
                {"level": i, "shape_zyx": list(segment.volume.level(i).shape)}
                for i in range(len(segment.volume.levels))
            ],
        }
        print(json.dumps(info, indent=2))


def cmd_render(args) -> None:
    from PIL import Image

    out = Path(args.out)
    with _open(args) as segment:
        region = args.region or segment.valid_bounding_region()
        rows, cols = output_shape(region, args.step)
        if rows * cols > args.max_pixels:
            raise SystemExit(
                f"{rows}x{cols} pixels per layer exceeds --max_pixels {args.max_pixels}; "
                "use a smaller --region or a larger --step"
            )
        renderer = Renderer(segment.volume, _settings(args))
        values = np.full((len(args.offsets), rows, cols), np.nan, dtype=np.float32)
        for (r, c), tile in renderer.iter_tiles(segment.surface, region, step=args.step, tile=args.tile):
            values[:, r:r + tile.values.shape[1], c:c + tile.values.shape[2]] = tile.values
        window = DisplayWindow.from_values(values)
        out.mkdir(parents=True, exist_ok=True)
        files = []
        for i, offset in enumerate(args.offsets):
            name = f"layer_{i:02d}_{offset:+06.1f}.png"
            Image.fromarray(window.to_uint8(values[i])).save(out / name)
            files.append(name)
        if args.save_raw:
            np.save(out / "layers.npy", values)
        meta = {
            "segment": segment.ref.name,
            "surface": segment.ref.surface_location,
            "volume": segment.ref.volume_location,
            "region": list(region.bounds),
            "step": args.step,
            "level": renderer.level_for_step(args.step),
            "offsets": list(args.offsets),
            "interpolation": args.interpolation,
            "window": [window.low, window.high],
            "valid_fraction": float(np.isfinite(values).any(axis=0).mean()),
            "files": files,
        }
        (out / "render.json").write_text(json.dumps(meta, indent=2))
        print(f"wrote {len(files)} layers of {rows}x{cols} to {out}")


def _default_disk_cache(args) -> None:
    """Keep fetched chunks in the default disk cache, unless the options say otherwise."""
    if args.no_disk_cache:
        if args.cache_dir or args.offline:
            raise SystemExit("--no_disk_cache excludes --cache_dir and --offline")
    elif args.cache_dir is None:
        args.cache_dir = str(default_cache_dir())
        if args.cache_max_gb is None:
            args.cache_max_gb = VIEW_CACHE_GB


def cmd_corrupt(args) -> None:
    _default_disk_cache(args)
    from .corruption_app import CorruptionApp, serve  # needs torch
    from .geometry import patch_from_surface

    with _open(args) as segment:
        patch = patch_from_surface(segment.surface, source=segment.ref.name)

        def renderer_for(offsets: tuple[float, ...]) -> Renderer:
            return Renderer(segment.volume, RenderSettings(offsets=offsets, interpolation=args.interpolation))

        server = serve(CorruptionApp(patch, renderer_for, name=segment.ref.name), args.host, args.port)
        host, port = server.server_address[:2]
        print(f"corruption page for {segment.ref.name}: http://{host}:{port}/   (Ctrl+C stops it)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


def cmd_view(args) -> None:
    _default_disk_cache(args)
    # A few cores stay free for the window while chunks are decoded.
    threads = max(4, min(32, (os.cpu_count() or 8) - 4))
    opened: dict = {}

    def open_in_background() -> None:
        try:
            opened["segment"] = _open(args, threads=threads)
        except BaseException as exc:  # re-raised below, on the main thread
            opened["error"] = exc

    # The catalog and the surface are fetched while napari (a slow import) loads.
    print("starting the viewer (loading napari takes a few seconds) ...", flush=True)
    opener = threading.Thread(target=open_in_background, name="open-segment")
    opener.start()
    from .viewer import SegmentViewer, use_gpu_on_wsl

    use_gpu_on_wsl()
    opener.join()
    if "error" in opened:
        raise opened["error"]
    with opened["segment"] as segment:
        if args.cache_dir:
            cap = "" if args.cache_max_gb is None else f", up to {args.cache_max_gb:g} GiB"
            print(f"disk cache: {args.cache_dir}{cap}")
        viewer = SegmentViewer(segment, _settings(args), level=args.level, region=args.region)
        viewer.run()


def build_parser() -> HyphenUnderscoreParser:
    parser = HyphenUnderscoreParser(prog="python -m vesuvius.surface_verifier", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="segments of a scroll and their registered volumes")
    p.add_argument("--scroll", required=True)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("info", help="surface and volume summary")
    _add_selection(p)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("render", help="write one PNG per depth layer for a region")
    _add_selection(p)
    _add_rendering(p)
    p.add_argument("--step", type=float, default=1.0, help="full-resolution pixels per output pixel")
    p.add_argument("--tile", type=int, default=1024, help="render tile size in output pixels")
    p.add_argument("--max_pixels", type=int, default=DEFAULT_MAX_PIXELS, help="refuse larger renders")
    p.add_argument("--save_raw", action="store_true", help="also write the float32 stack as layers.npy")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("view", help="napari viewer, 2D and 3D (needs the 'gui' extra)")
    _add_selection(p)
    p.add_argument("--region", type=Region.parse, help="start on row,col,height,width (full-resolution pixels)")
    p.add_argument("--offsets", type=parse_offsets, default=parse_offsets(VIEW_OFFSETS),
                   help=f"depths along the normal in voxels: 'start:stop:step' or 'a,b,c' (default {VIEW_OFFSETS})")
    p.add_argument("--level", type=int, default=0, help="pyramid level to show (default 0, full resolution)")
    p.add_argument("--interpolation", choices=("bicubic", "linear"), default="bicubic")
    p.add_argument("--no_disk_cache", action="store_true", help="keep fetched chunks in memory only")
    p.set_defaults(func=cmd_view)

    p = sub.add_parser("corrupt", help="local web page to apply corruptions to a sample and see the slabs (needs the 'models' extra)")
    _add_selection(p)
    p.add_argument("--host", default="127.0.0.1", help="address to serve on (default: this machine only)")
    p.add_argument("--port", type=int, default=8765, help="port to serve on (0 picks a free one)")
    p.add_argument("--interpolation", choices=("bicubic", "linear"), default="bicubic")
    p.add_argument("--no_disk_cache", action="store_true", help="keep fetched chunks in memory only")
    p.set_defaults(func=cmd_corrupt)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
