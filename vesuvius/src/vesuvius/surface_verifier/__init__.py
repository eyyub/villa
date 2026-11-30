"""Data loading and rendering for an algorithm-independent surface verifier.

Select a segment and its CT volume (:mod:`.data`), cut editable patches of its
vertex grid (:mod:`.geometry`), and render CT layers along it with fixed settings
(:mod:`.render`). :mod:`.frames` draws views of a flattened segment progressively
in the background and :mod:`.viewer` shows them in napari, in 2D and 3D; the
command line is ``python -m vesuvius.surface_verifier``.

Training examples are made by modules that need torch and are imported by name:
:mod:`.sample` (a current segment and an extension, whose grid cells are the
candidates), :mod:`.corruptions`, :mod:`.examples` (the image, masks and labels
of one example), :mod:`.dataset` (batches for training, from several scrolls),
:mod:`.model` (the network: one probability per candidate), :mod:`.metrics` and
:mod:`.train` (training and evaluation), and :mod:`.corruption_app` and
:mod:`.prediction_app` (a local web site to try corruptions by hand and to look
at the network's scores).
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
