"""The command line against the synthetic plane/volume of test_data_render."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from vc_reader import tifxyz

from vesuvius.surface_verifier.__main__ import build_parser, default_cache_dir, main

from .test_data_render import SPACING, expected, plane_xyz, volume_path  # noqa: F401


@pytest.fixture
def surface_dir(tmp_path):
    path = tmp_path / "plane.tifxyz"
    tifxyz.write(path, tifxyz.Surface(plane_xyz(), scale=(1 / SPACING, 1 / SPACING)))
    return path


def test_cli_render_writes_layers_and_metadata(surface_dir, volume_path, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "out"
    main([
        "render", "--surface", str(surface_dir), "--volume-path", volume_path,
        "--region", "4,4,32,40", "--offsets=-2:2:2", "--tile", "16", "--save-raw", "--out", str(out),
    ])
    meta = json.loads((out / "render.json").read_text())
    assert meta["offsets"] == [-2.0, 0.0, 2.0] and meta["level"] == 0 and meta["valid_fraction"] == 1.0
    raw = np.load(out / "layers.npy")
    assert raw.shape == (3, 32, 40)
    for layer, offset in zip(raw, meta["offsets"]):
        np.testing.assert_allclose(layer, expected(offset), atol=1e-3)
    images = [np.asarray(Image.open(out / name)) for name in meta["files"]]
    assert all(img.shape == (32, 40) for img in images)
    assert images[0].mean() < images[1].mean() < images[2].mean()


def test_cli_render_refuses_oversized_output(surface_dir, volume_path, tmp_path):  # noqa: F811
    with pytest.raises(SystemExit, match="exceeds --max_pixels"):
        main([
            "render", "--surface", str(surface_dir), "--volume-path", volume_path,
            "--max-pixels", "100", "--out", str(tmp_path / "o"),
        ])


def test_cli_info(surface_dir, volume_path, capsys):  # noqa: F811
    main(["info", "--surface", str(surface_dir), "--volume-path", volume_path])
    info = json.loads(capsys.readouterr().out)
    assert info["full_shape"] == [52, 52] and info["stored_shape"] == [13, 13]
    assert [level["shape_zyx"] for level in info["volume_levels"]] == [[64, 64, 64], [32, 32, 32], [16, 16, 16]]


def test_cli_view_options():
    parser = build_parser()
    args = parser.parse_args(
        ["view", "--scroll", "S", "--segment", "G", "--level", "2", "--offsets=-4:4:2", "--region", "1,2,3,4",
         "--cache-max-gb", "5"]
    )
    assert args.level == 2 and args.offsets == (-4.0, -2.0, 0.0, 2.0, 4.0) and args.region.bounds == (1, 2, 4, 6)
    assert args.cache_max_gb == 5.0 and not args.no_disk_cache
    defaults = parser.parse_args(["view", "--scroll", "S", "--segment", "G"])
    # Level 0, and enough depth layers for the 3D slab.
    assert defaults.level == 0 and defaults.offsets[0] == -32.0 and len(defaults.offsets) == 65
    assert defaults.cache_dir is None and defaults.cache_max_gb is None  # the viewer fills in its cache


def test_default_cache_dir_follows_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_cache_dir() == tmp_path / "vesuvius" / "surface_verifier"
