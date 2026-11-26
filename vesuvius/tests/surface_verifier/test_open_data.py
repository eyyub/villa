"""Smoke test against the public Open Data catalog (network; run with ``-m network``)."""

from __future__ import annotations

import numpy as np
import pytest

from vesuvius.surface_verifier import Region, Renderer, RenderSettings, find_segment, open_segment

pytestmark = pytest.mark.network

SCROLL, SEGMENT, VOLUME = "PHerc0172", "20250917143559", "20241024131838"


def test_catalog_segment_streams_and_renders():
    ref = find_segment(SCROLL, SEGMENT, VOLUME)
    assert ref.volume_id == VOLUME and ref.spacing_um == pytest.approx(7.91)
    assert ref.surface_location.rstrip("/").endswith(".tifxyz")
    with open_segment(ref, memory_cache_bytes=256 << 20) as segment:
        assert segment.full_shape == (12600, 13740)
        renderer = Renderer(segment.volume, RenderSettings(offsets=(-4.0, 0.0, 4.0)))
        result = renderer.render(segment.surface, Region(6000, 6000, 64, 64))
        assert result.values.shape == (3, 64, 64) and result.valid.all()
        # Papyrus, not fill: real intensity variation in every layer.
        assert all(np.nanstd(layer) > 5.0 for layer in result.values)
        overview = renderer.render(segment.surface, segment.valid_bounding_region(), step=64)
        assert overview.level == 5 and 0.5 < overview.valid.mean() < 1.0


def test_unknown_volume_is_reported_with_the_candidates():
    with pytest.raises(LookupError, match="registered volumes"):
        find_segment(SCROLL, SEGMENT, "no-such-volume")
