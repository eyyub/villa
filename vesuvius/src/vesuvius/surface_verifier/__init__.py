"""Data loading and rendering for an algorithm-independent surface verifier.

Select a segment and its CT volume (:mod:`.data`), cut editable patches of its
vertex grid (:mod:`.geometry`), and render CT layers along it with fixed settings
(:mod:`.render`). :mod:`.frames` draws views of a flattened segment progressively
in the background and :mod:`.viewer` shows them in napari, in 2D and 3D; the
command line is ``python -m vesuvius.surface_verifier``.
"""

from .data import (
    Region,
    SegmentData,
    SegmentRef,
    find_segment,
    list_segments,
    localize,
    open_local_segment,
    open_segment,
)
from .geometry import MeshPatch, extract_patch, patch_from_surface
from .render import DisplayWindow, Renderer, RenderResult, RenderSettings, parse_offsets

__all__ = [
    "DisplayWindow",
    "MeshPatch",
    "Region",
    "RenderResult",
    "RenderSettings",
    "Renderer",
    "SegmentData",
    "SegmentRef",
    "extract_patch",
    "find_segment",
    "list_segments",
    "localize",
    "open_local_segment",
    "open_segment",
    "parse_offsets",
    "patch_from_surface",
]
