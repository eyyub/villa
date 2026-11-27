"""The corruption page's server side, on a rolled sheet with a stand-in for the CT."""

from __future__ import annotations

import base64
import json
import threading
import urllib.request

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vesuvius.surface_verifier.__main__ import build_parser  # noqa: E402
from vesuvius.surface_verifier.corruption_app import CorruptionApp, change_of, serve  # noqa: E402

from .test_examples import RADIUS, RadiusAsCT, rolled_sheet  # noqa: E402


class Layers(RadiusAsCT):
    def __init__(self, offsets):
        self.offsets = offsets


@pytest.fixture
def app():
    return CorruptionApp(rolled_sheet(), Layers, name="rolled")


def array(text, dtype=np.uint8):
    return np.frombuffer(base64.b64decode(text), dtype=dtype)


REQUEST = {"place": {"row": 30, "col": 40}, "extension": {"side": "right", "width": 3}, "layers": 5, "spacing": 2.0}


def test_a_scene_without_steps_is_the_clean_example_twice(app):
    out = app.scene(REQUEST)
    assert "error" not in out and out["shape"] == [5, 240, 240] and out["offsets"] == [-4.0, -2.0, 0.0, 2.0, 4.0]
    assert out["origin"] == [17, 27] and out["middle"] == [30, 40] and out["block"] == 27 and out["grid"] == [26, 26]
    clean, corrupted = out["clean"], out["corrupted"]
    assert clean == corrupted and out["steps"] == []
    slab = array(clean["slab"]).reshape(5, 240, 240)
    known, candidate = (array(clean[name]).reshape(240, 240).astype(bool) for name in ("known", "candidate"))
    cell = array(clean["cell"], "<i4").reshape(240, 240)
    # The stand-in CT is the distance from the axis and the normal points at the axis: each layer is darker than the one before.
    means = slab[:, known].mean(axis=1)
    assert (np.diff(means) < -50).all()
    # Three columns of twelve squares are candidates; square (r, c) of the block has the number r * 26 + c.
    assert clean["candidates"] == 36 and clean["wrong_candidates"] == 0 and candidate.sum() == 36 * 400
    assert set(np.unique(cell[candidate]) % 26) == {13, 14, 15} and (cell[~known] == -1).all()
    assert clean["left_out"] is None

    # The page already has the clean example: it is not sent again.
    again = app.scene({**REQUEST, "have": out["key"]})
    assert "clean" not in again and again["corrupted"] == corrupted


def test_a_step_corrupts_the_chosen_candidates_and_only_changes_the_slab_there(app):
    clean = app.scene(REQUEST)
    chosen = [[26, 42], [27, 42]]  # absolute (row, col) of two squares in the last column of the extension
    out = app.scene({**REQUEST, "have": clean["key"], "steps": [{"kind": "Shift", "amount": -6.0, "cells": chosen}]})
    assert "error" not in out and "clean" not in out
    (step,) = out["steps"]
    assert step["kind"] == "Shift" and step["values"]["distance"] == -6.0
    assert step["vertices"] == 6 and step["least_move"] == pytest.approx(6.0, abs=1e-3) == step["most_move"]

    before = array(clean["clean"]["slab"]).reshape(5, 240, 240)
    after = array(out["corrupted"]["slab"]).reshape(5, 240, 240)
    wrong = array(out["corrupted"]["wrong"]).reshape(240, 240).astype(bool)
    cell = array(out["corrupted"]["cell"], "<i4").reshape(240, 240)
    # The squares with a moved point at a corner or next to one are wrong: rows 7..12 of the block, columns 13..15.
    numbers = {int(n) for n in np.unique(cell[wrong])}
    assert numbers == {r * 26 + c for r in range(7, 13) for c in (13, 14, 15)} and out["corrupted"]["wrong_candidates"] == 18
    # Outside them the slab is the clean one, voxel for voxel; inside, the points were moved 6 voxels off the sheet.
    assert np.array_equal(before[:, ~wrong], after[:, ~wrong])
    assert np.abs(after[:, wrong].astype(int) - before[:, wrong]).max() > 20

    # A second step is applied on top of the first, at another place.
    both = app.scene({**REQUEST, "steps": [{"kind": "Shift", "amount": -6.0, "cells": chosen},
                                           {"kind": "Hinge", "amount": 25.0, "vary": 0.5, "cells": [[33, 41]]}]})
    assert [s["kind"] for s in both["steps"]] == ["Shift", "Hinge"] and both["steps"][1]["values"]["angle"] == 25.0
    assert both["steps"][1]["wrong"] > 18

    # With no squares given, the whole extension is corrupted.
    whole = app.scene({**REQUEST, "steps": [{"kind": "Stretch", "amount": 0.2}]})
    assert whole["steps"][0]["vertices"] == 81 and whole["corrupted"]["wrong_candidates"] == 36


def test_both_ways_of_drawing_and_the_augmentation(app):
    scale = app.scene({**REQUEST, "image": "scale"})
    assert "error" not in scale and scale["shape"] == [5, 240, 240] and scale["block"] == 27
    # The same sample in both ways: a step chosen in one is the same step in the other.
    step = {"kind": "Shift", "amount": 5.0, "cells": [[26, 42]]}
    one, other = app.scene({**REQUEST, "steps": [step]}), app.scene({**REQUEST, "image": "scale", "steps": [step]})
    assert one["origin"] == other["origin"] and one["steps"] == other["steps"]
    moved = app.scene({**REQUEST, "displace": {"size": 1.0, "seed": 3}})
    assert moved["key"] != app.scene(REQUEST)["key"] and moved["clean"] == moved["corrupted"]


def test_what_cannot_be_done_is_reported_not_raised(app):
    def error(**changes):
        return app.scene({**REQUEST, **changes}).get("error", "")

    assert "unknown corruption" in error(steps=[{"kind": "Twist", "amount": 1.0}])
    assert "step 1 (Shift): none of the chosen cells is a candidate" in error(steps=[{"kind": "Shift", "amount": 4, "cells": [[30, 31]]}])
    assert "reaches past the surface grid" in error(place={"row": 2, "col": 40})
    assert "image must be one of" in error(image="other")
    assert "must be positive" in error(spacing=0)
    with pytest.raises(ValueError, match="unknown corruption"):
        change_of({"kind": "Twist"})


def test_the_page_and_its_two_calls_are_served(app):
    server = serve(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "<title>Corruptions on a sample</title>" in page and "/api/scene" in page
        info = json.load(urllib.request.urlopen(base + "/api/segment"))
        assert info["name"] == "rolled" and info["shape"] == [70, 80] and info["spacing"] == 20.0
        assert array(info["valid"]).size == 70 * 80

        def post(body: bytes):
            call = urllib.request.Request(base + "/api/scene", data=body, headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(call))

        assert post(json.dumps(REQUEST).encode())["shape"] == [5, 240, 240]
        assert "error" in post(json.dumps({**REQUEST, "image": "other"}).encode())
        with pytest.raises(urllib.error.HTTPError) as bad:
            post(b"not json")
        assert bad.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/nothing")
        assert missing.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_the_command_line_has_the_corrupt_command():
    args = build_parser().parse_args(["corrupt", "--scroll", "PHerc0172", "--segment", "1", "--port", "0"])
    assert args.command == "corrupt" and args.port == 0 and args.host == "127.0.0.1"
