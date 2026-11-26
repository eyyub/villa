# surface_verifier

Data loading and rendering for an algorithm-independent surface verifier: select a
segment and its CT volume, cut editable patches of its vertex grid, and render CT
layers along the surface with fixed settings, in a shared pixel frame. Everything
reads through `vc_reader`; CT is never loaded whole.

## Selecting data

```python
from vesuvius.surface_verifier import Region, find_segment, open_segment, open_local_segment

ref = find_segment("PHerc0172", "20250917143559")            # volume: first registered, or volume_id=...
segment = open_segment(ref, cache_dir="~/vcr_cache")          # streams from S3/HTTPS
segment = open_segment(ref, data_root="/data/open-data")      # local mirror of the bucket, where present
segment = open_local_segment("/data/seg.tifxyz", "/data/volume.zarr")  # paths or URLs, no catalog
```

* `find_segment` uses the Open Data catalog (`vc_reader.load`): it picks the
  segment's tifxyz surface registered to the volume, with its XYZ→volume affine
  and voxel spacing. `list_segments(scroll)` lists segments and their volumes.
* Remote chunks are fetched on demand. `cache_dir` keeps them on disk (at most
  `cache_max_bytes`, oldest dropped first), `offline=True` reads only that
  cache, and `memory_cache_bytes` bounds the decoded chunks kept in RAM (least
  recently used dropped first).
* `data_root` mirrors the bucket's key layout (`<root>/PHerc0172/volumes/...`);
  locations missing from the mirror still stream.

## Coordinates

* Surface vertices are XYZ in level-0 voxels of the volume (the registration
  affine is applied on open). Volume arrays are ZYX.
* A `Region(row, col, height, width)` is in **full-resolution surface pixels**,
  the pixels of a `vc_render_tifxyz` render: stored grid cell = pixel × `scale`.
  The flattened image is `segment.full_shape` (stored shape / scale).
* A render of `region` at `step` has pixel `(i, j)` at surface pixel
  `(region.row + i*step, region.col + j*step)`.
* Layer offsets are signed distances along the unit surface normal (column ×
  row direction of the grid), in level-0 voxels.

## Patches

`extract_patch(surface, region, margin_cells=3)` returns a `MeshPatch`: a
read-only copy of the stored vertices around `region`, with its offset in the
source grid. `patch.with_geometry(xyz=..., valid=...)` returns an edited copy;
the original is never modified. A patch renders in the same pixel frame as its
source surface (identically inside the margin), so original and edited
geometry can be compared pixel for pixel. `patch.vertex_normals()` gives
`vc_reader`'s bicubic patch normals at the vertices.

## Rendering

```python
from vesuvius.surface_verifier import Renderer, RenderSettings, DisplayWindow, parse_offsets

renderer = Renderer(segment.volume, RenderSettings(offsets=parse_offsets("-8:8:2")))
result = renderer.render(segment.surface, Region(6000, 6000, 512, 512))   # (layers, 512, 512) float32
overview = renderer.render(segment.surface, segment.valid_bounding_region(), step=32)
for (r, c), tile in renderer.iter_tiles(segment.surface, big_region, tile=1024): ...
window = DisplayWindow.from_values(result.values)     # reuse it for every compared image
```

* Sampling is `vc_reader.grid.sample_grid`: bicubic surface positions and
  normals, trilinear CT. Values are raw CT; NaN where the surface has no point.
* `level=None` picks the pyramid level from the step (level `floor(log2(step))`),
  so overviews of large segments read coarse levels only.
* Normalize for display with one fixed `DisplayWindow` per comparison, never per
  image.

## Command line

```bash
python -m vesuvius.surface_verifier list --scroll PHerc0172
python -m vesuvius.surface_verifier info --scroll PHerc0172 --segment 20250917143559
python -m vesuvius.surface_verifier render --scroll PHerc0172 --segment 20250917143559 \
    --region 6000,6000,512,512 --offsets=-8:8:2 --cache-dir ~/vcr_cache --out renders/
python -m vesuvius.surface_verifier view --scroll PHerc0172 --segment 20250917143559   # napari, see Viewer
```

`render` writes one windowed PNG per layer, `render.json` (selection, region,
step, level, offsets, window) and, with `--save-raw`, the float32 stack as
`layers.npy`. Without `--region` it renders the segment's valid extent; it
refuses outputs over `--max-pixels` per layer. `--surface PATH --volume-path PATH`
replaces the catalog selection. Offsets starting with `-` need `=`.

## Viewer

The viewer is napari, from the `gui` extra:

```bash
cd vesuvius
uv run --extra volume-only --extra gui python -m vesuvius.surface_verifier view \
    --scroll PHerc0172 --segment 20250917143559
```

napari, magicgui and PyQt6 are only in the optional `gui` extra, so keep
`--extra gui` in every `uv sync` of this environment: `uv sync` makes the
environment match exactly the extras it is given and uninstalls everything
else, so `uv sync --extra volume-only` alone removes napari
(`uv sync --inexact` keeps extra packages). `uv run` only adds what is missing
and never removes anything unless given `--exact`; with `--extra gui` it also
installs napari into a new or recreated `.venv`.

It opens on the whole segment and never waits for CT: every camera move is
answered at once with what is already loaded (coarser levels standing in for
missing chunks), and the picture sharpens while the chunks under the view are
read in the background, nearest the centre first. Only chunks under views are
read; the reader's caches keep the recent ones.

| Input | Action |
| --- | --- |
| wheel / drag | zoom / pan (in 3D, drag rotates) |
| W A S D (held), middle-button drag | move over the surface, in 2D and 3D |
| depth slider, Ctrl+wheel, left/right arrows | move along the surface normal (2D) |
| "3D view" (or napari's 2D/3D button) | a box around the view centre as a volume, over a sheet of the whole segment |
| map (top right): click or drag | move the view there |
| "level" | the pyramid level shown |
| "3D depth scale" | stretch the slab along the normal (1 is true to scale) |
| "contrast per level", "contrast from view" | automatic window per level / window from what is on screen |
| "fit segment" | back to the whole segment |

* **Level.** Chosen in the dock or with `--level` (default 0, full resolution);
  zooming never changes it. Level `k` shows CT pyramid level `k`: zoomed in, its
  own pixels magnified (one pixel = `2**k` surface pixels); zoomed out, sampled
  at screen resolution. A view that would need more than about 8 M pixels of the
  level (the whole segment at level 0) is drawn as an overview from the level
  nearest the screen resolution instead; the status says `overview: level N` and
  `zoom in to load level K`.
* **Map.** A small picture of the whole segment, with a yellow rectangle on
  the area on screen (2D) or the box being rendered (3D) and a cross on the
  view's centre; zoomed far in, the rectangle stays a visible mark. Clicking or
  dragging on the map moves the view there, keeping the zoom (and the 3D angle).
* **Moving.** W, A, S and D (held down) and a middle-button drag move the view
  over the surface: the camera's centre stays on the surface plane and inside
  the segment, whatever the 3D angle. napari's own Shift+drag in 3D pans in the
  screen plane instead, which lifts the centre off the surface when tilted.
  The keys go to the canvas: click it once if another panel has the keyboard.
* **Status.** The dock and the overlay name the level on screen, the depth (or
  the 3D box size), and `loading NN%` while pixels still come from coarser
  levels. In 2D the overlay also gives the pixel and XYZ volume position under
  the cursor.
* **Depth.** `--offsets` (default `-32:32:1`) are the layers: the 2D slider's
  positions and the thickness of the 3D slab. 2D frames sample only the layer
  on screen.
* **3D.** napari's volume rendering of the flattened slab (depth x row x col):
  the traced sheet is the flat middle plane, neighbouring sheets lie above and
  below. The layer controls choose the rendering (attenuated MIP by default,
  MIP, iso-surface, a cutting plane, ...).
* **3D box.** What is rendered in 3D is a box around the view's centre (its red
  outline), sized by a budget (48 M voxels, at most 2048 pixels a side or the
  graphics card's 3D texture limit) and not by the canvas, because a turned
  camera sees past the rectangle under it. Zooming in magnifies the box and
  never crops or reloads it. Zoomed out past the level's own pixels, the box
  is sampled at the power of two nearest the screen resolution, from the level
  matching that step (the status then says `overview: level N`), with the depth
  layers thinned to the same spacing: the same budget reaches twice as far per
  step, and from the step at which the whole segment fits, the box is the whole
  segment at every zoom and position (levels 3 and up for a 15000-pixel
  segment). The box follows the view's centre in steps of 128 of its pixels.
  Under it lies a coarse sheet of the whole segment at the surface's depth
  (layer `<name>: whole segment`), so the surroundings of the box and the
  segment's shape are always on screen.
* **Comparison.** `SegmentViewer(segment, settings, panels={"original": surface,
  "edited": patch})` shows the geometries side by side (napari grid mode) with
  one camera, level, depth and contrast.
* **Caches.** `view` keeps fetched chunks on disk under
  `~/.cache/vesuvius/surface_verifier` (`$XDG_CACHE_HOME` if set), 20 GiB at
  most, so places seen before open at once; `--cache-dir`, `--cache-max-gb` and
  `--no-disk-cache` change that. `--memory-cache-gb` (default 2) bounds the
  decoded chunks kept in RAM.
* **Graphics under WSL.** WSLg's OpenGL defaults to a software renderer
  (llvmpipe), which makes every redraw slow. When Mesa's D3D12 driver is
  installed the viewer selects it (`GALLIUM_DRIVER=d3d12`) unless a driver is
  already chosen in the environment (`viewer.use_gpu_on_wsl`).
* **Start-up time** is mostly Python importing napari. On WSL a virtual
  environment on a Windows drive (`/mnt/...`) is slow to import from; one on
  the Linux filesystem (`UV_PROJECT_ENVIRONMENT=~/.venvs/vesuvius`) avoids that.

`frames.py` is the viewer-independent part: `FrameSource` plans a view, draws it
from the caches (`vc_reader.grid.sample_grid_cached`) and reads what it lacked in
blocks; `FrameLoop` runs that on background threads and hands every frame to a
callback, the latest view always winning. `view_for_camera` turns a camera
(centre, zoom, canvas) into the 2D view to ask for and `box_for_camera` into the
3D box. `minimap.py` is the map widget.

## Tests

```bash
cd vesuvius
pytest tests/surface_verifier                 # offline: synthetic volume with known values
                                              # (napari tests skip without the gui extra)
pytest tests/surface_verifier -m network      # streams a published PHerc0172 segment
```

The offline tests render a plane through a volume whose values are linear in x,
so every sampled value, layer direction, pyramid level, tile seam and hole is
checked against a closed form; the frame loop and the viewer (headless) are
checked on the same data.
