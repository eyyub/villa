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

## Flattening a window

A segment's rows and columns are the flat layout of whichever tool wrote it (a
tracer, `flatboi`). `flatten` computes a layout from a window's 3D points
alone, so windows from any source are laid out by one rule.

```python
from vesuvius.surface_verifier.flatten import flatten, pixel_points, reflatten_patch

patch = extract_patch(segment.surface, region, margin_cells=4)
layout = flatten(patch.xyz, patch.valid)        # flat position of every vertex, in voxels
points = pixel_points(patch, layout, origin=(80, 80), shape=(400, 400), method="direct")
image = renderer.render_points(points.xyz, points.normals)   # (layers, 400, 400); NaN without a point
even = reflatten_patch(patch, layout=layout)    # the layout as an ordinary patch, e.g. for the viewer
```

* `flatten` places the vertices so that flat distances match the 3D distances
  between them as closely as a flat layout can (as-rigid-as-possible, solved to
  convergence). Position and rotation are those of the incoming grid. Missing
  vertices are left out; `layout.distortion` is infinite when triangles came out
  folded over, which the solve does not prevent.
* `left_out(xyz, valid, layout)` says why a window is not used as a clean
  example, or `None`: `"mirrored triangle"` when the layout came out folded
  over, `"jump"` when two neighbouring vertices are more than three times the
  window's median neighbour distance apart (re-gridding can put the two sides
  of a hole in the traced surface next to each other).
* `pixel_points` gives every pixel of a flat image its 3D point and normal, in
  one of two ways. `"direct"` finds the pixel's place among the patch's own
  vertices and interpolates their points once. `"regrid"` first puts the patch
  on an even grid of the layout and interpolates that, which is what rendering
  `reflatten_patch`'s result gives. Both are supported; they agree to a fraction
  of a voxel on smooth surface, and `"direct"` reaches further next to missing
  vertices.
* `Renderer.render_points` reads the CT at prepared points with the renderer's
  own level, interpolation and offsets, so these images and `render`'s are read
  identically.
* The layout of a window depends on how much surface is flattened together:
  cut every window to be compared or mixed by the same rule. `cut_window` is
  that rule, and using it is optional:

  ```python
  from vesuvius.surface_verifier.flatten import cut_window, left_out

  patch = patch_from_surface(segment.surface)
  window = cut_window(patch, center=(300.3, 300.7), shape=(256, 256), step=1.0)   # centre as (row, col) in the grid
  if left_out(window.patch.xyz, window.patch.valid, window.layout) is None:
      points = pixel_points(window.patch, window.layout, origin=window.origin, shape=(256, 256))
  ```

  The window is sized by the image, in voxels along the surface (`shape * step`),
  not by a number of vertices, so grids of any spacing flatten the same amount
  of surface. It flattens the vertices the image shows and no more;
  `margin=` (voxels, default 0) adds surface on every side. On real segments no
  margin made the image's layout settle (it still moved by 0.6 voxel RMS between
  margins of 320 and 640 voxels), so the default has none.

## Samples and corruptions

A `Sample` is one moment of a tracer's growth: a block of the vertex grid, which
of its vertices are the **current segment** (already traced) and which are the
**extension** (proposed). Vertices that are neither are not shown to the
network. Every grid cell that exists only because of the extension is one
**candidate**, with its own label: an extension of 40 cells is 40 candidates.
`sample.py`, `corruptions.py` and `examples.py` use torch and need the `models`
extra; the rest of the package does not.

```python
import torch
from vesuvius.surface_verifier.corruptions import CannotApply, Hinge, OneOf, Shift, Stretch
from vesuvius.surface_verifier.sample import draw_sample

generator = torch.Generator().manual_seed(0)
sample = draw_sample(block, generator)            # block: a MeshPatch around the image's centre
sample.candidates()                               # (rows - 1, cols - 1): the cells that are candidates
corrupt = OneOf((Hinge(), Shift(share=(0.3, 1.0), vary=0.5), Stretch()))
try:
    sample = corrupt(sample, generator)
except CannotApply:
    ...                                           # draw again
sample.wrong                                      # (rows - 1, cols - 1): the candidates that are wrong
```

* **Extensions.** `extension_masks` puts the current segment on one side of a
  border that crosses the block and the extension beyond it, on any of the four
  sides. `width` is how many vertices deep the extension is, `ragged` how much
  the border may step from one row or column to the next (0 is a straight
  line), and `square` keeps one grid cell. On a ragged border some extension
  vertices touch the current segment only at a corner. `draw_extension` draws
  the three shapes (`square`, `ragged`, `strip`) equally often on a random side.
  By default the block's middle vertex is at the border, in the current segment.
* **A candidate is a cell, not a vertex.** The surface is made of grid cells
  with four existing corners, and a vertex alone has no surface. The generator
  never makes an extension vertex that completes no cell.
* **Corruptions** move extension vertices and nothing else: no mask changes, so
  the masks carry no information about the labels. Each measures a vertex from
  its *base*, the nearest vertex of the current segment.
  * `Hinge`: the extension leaves the sheet at an angle; a vertex `d` voxels from
    its base moves `d * sin(angle)` off the sheet. The angle is raised where
    needed so that the vertex that moves most moves at least `least` voxels.
  * `Shift`: vertices move along their normal.
  * `Stretch`: vertices slide along the surface, away from their base or towards
    it; they stay on the sheet.
  * `OneOf`: one of several, drawn with weights.
  * `share=(low, high)` corrupts only a compact part of the extension, so one
    sample holds right and wrong candidates. `vary` makes the amount differ
    smoothly across the extension, from the drawn amount to `1 + vary` times it.
* **Labels.** A candidate is wrong when a corruption changed its surface: a
  moved vertex is one of its corners, or is next to one of them (the surface
  inside a cell is interpolated from its corners and their neighbours). The
  other candidates stay right. `wrong=False` on a corruption (for example
  `Stretch(wrong=False)`) makes it an augmentation that sets no label.
  `sample.recipe` lists every step with the values drawn.
* **Randomness** comes only from the `torch.Generator` passed in: the same seed
  gives the same sample.

### Whole examples

`examples.py` runs the chain for one training example:

```python
from vesuvius.surface_verifier import Renderer, RenderSettings, patch_from_surface
from vesuvius.surface_verifier.examples import ExampleSettings, example_of, make_example

patches = [patch_from_surface(segment.surface) for segment in segments]
renderers = [Renderer(segment.volume, RenderSettings(offsets=offsets)) for segment in segments]
example = make_example(patches, renderers, generator, ExampleSettings(cells=(12, 12), per_cell=20))
example.image           # (layers, rows, cols) float32 CT, `fill` where there is no surface
example.known           # (rows, cols): the pixel has a 3D point
example.candidate       # (rows, cols): the pixel shows a candidate
example.wrong           # (rows, cols): the pixel shows a wrong candidate
example.cell            # (rows, cols): the number of the grid cell the pixel lies in, -1 without a point
example.cell_known      # (cells rows, cells cols): the cell shown there has its pixels (False: a block of `fill`)
example.cell_candidate  # (cells rows, cells cols): the cell shown there is a candidate
example.cell_wrong      # (cells rows, cells cols): the cell shown there is a wrong candidate
example.labels()        # {cell number: wrong?} for every candidate the image shows
example.sample          # what it was made from, with its recipe and its labels per cell
```

* **Two ways of drawing the image** (`ExampleSettings.image`):
  * `"cells"`, the default: the image is drawn on the grid itself
    (`flatten.grid_points`). It shows `cells` grid cells, each as a block of
    `per_cell` x `per_cell` pixels whatever the distances between its vertices,
    so the candidates form a regular grid: cell `(a, b)` of the image is the
    pixels `[a * per_cell : (a + 1) * per_cell, b * per_cell : (b + 1) * per_cell]`.
    What follows the distance between vertices is the scale of the papyrus
    inside a cell: 26 voxels between vertices drawn on 20 pixels is 1.3 voxels a
    pixel. The default `per_cell` of 20 is the distance between the vertices of
    the published segments, so a pixel is about a voxel there.
  * `"scale"`: one pixel is `step` voxels of surface everywhere (`cut_window`,
    `pixel_points`), and the image is `shape` pixels. A cell is then as many
    pixels wide as its vertices are apart; `cell_known`, `cell_candidate` and
    `cell_wrong` are None.

* A place is drawn uniformly over the vertices of all segments; `draw_block`
  takes the vertices around it (the cells shown and 4 vertices more each way;
  1.5 times the image for `"scale"`).
* `check` (on by default) leaves out the places that cannot be laid flat or hold
  a jump (`flatten.left_out`), for both ways of drawing.
* Whether the example is corrupted is drawn first (`corrupted_share`); a draw
  that cannot be finished is drawn again with the same choice, so the share
  holds. By default a corruption takes 30% to 100% of the extension and its
  amount varies by half across it.
* `augmentations` are applied to clean and corrupted examples alike. The default
  is `Sometimes(Displace(), 0.5)`: every vertex moves by a smooth random field of
  at most 1 voxel, in half of the examples.
* `example_of(sample, renderer, settings)` is the second half on its own (window,
  leave-out check, image, masks). A tracer's current segment and extension go
  through it unchanged at inference.
* The CT chunks must be on local disk for this to be fast (at about 250 x 250 pixels,
  about 20 ms an example for `"cells"` and 50 ms for `"scale"`; the first read
  of a place downloads).

### Dataset

`dataset.py` gives the examples as a torch dataset, made on the fly:

```python
from vesuvius.surface_verifier import find_segment
from vesuvius.surface_verifier.dataset import ExampleDataset, SegmentSource, example_loader
from vesuvius.surface_verifier.examples import ExampleSettings

offsets = tuple(float(v) for v in range(-16, 17))                      # 33 layers, 1 voxel apart
sources = [SegmentSource(find_segment("PHerc0172", segment_id), offsets=offsets, cache_dir="~/vcr_cache")
           for segment_id in segment_ids]
dataset = ExampleDataset(sources, ExampleSettings(image="cells"), length=10_000, seed=0)
for batch in example_loader(dataset, batch_size=16, num_workers=8):
    batch["image"]            # (16, 33, 240, 240) float32: the slabs; image[:, None] for a 3D convolution
    batch["candidate"]        # (16, 240, 240) bool, with "known", "wrong" and "cell" (int64) per pixel
    batch["cell_candidate"]   # (16, 12, 12) bool, with "cell_known" and "cell_wrong": one element per grid cell
    batch["corrupted"]        # (16,) bool
```

* A batch is a dict; the module's docstring lists every entry. `image` holds the
  CT values as stored (0 to 255 for an 8-bit scan) and the settings' `fill`
  where `known` is False. With `image="scale"` the per-cell masks are absent.
* **Example `index` depends on the dataset's `seed` and on `index` only**, so the
  same dataset gives the same examples whatever the number of workers, the
  batch size or the order. A validation set is a dataset with its own seed.
* Each process opens the segments it reads (`SegmentSource.open`); the segments
  of one scroll share one CT pyramid and its caches in a process.
  `memory_cache_bytes` (512 MiB by default) is per process and per scroll.
* A `Source` is anything picklable with `open() -> (MeshPatch, renderer)`, a
  `scroll` name and `weight()` (its number of vertices); with `renderer()` too,
  the CT can be read without the surface in memory.
* A batch also has `grid`, the rows and columns of cells of each example's
  block, and `origin`, its first vertex: cell number `n` is cell
  `(n // cols, n % cols)` of the block.
* **Several scrolls, one held out.** `catalog_sources(["PHerc0172", "PHercParis4"],
  per_scroll=2, offsets=offsets)` lists segments of the catalog's scrolls, and
  `hold_out(sources, "PHerc0814")` gives the sources to train on and those of the
  scroll kept unseen. Every batch names the `scroll` and the `segment` of each
  example. With `balance="scroll"` (the default) every scroll is drawn as often
  as another, and within a scroll a segment in proportion to its vertices;
  `balance="points"` draws every vertex of every segment as often as another.
* A segment is opened in a process when an example is first drawn from it, and a
  process keeps at most `opened` (16) of them.
* The CT chunks must be on local disk (`cache_dir`) for this to be fast: the
  first read of a place downloads them. Two things avoid reading the CT again
  and again. **`StreamDataset(sources, settings, length=, places=512, reuse=32,
  blocks_dir=)`** gives examples without end (one for every `index >= 0`) and
  makes `reuse` of them from every block it reads, each with its own
  extension, corruption and augmentations; `places` blocks are in use at a
  time, and the sampler `Onward(length)` gives a loader the next `length`
  indices on every pass. **`store_examples(dataset, folder)`** writes the
  examples of a dataset to files once and **`StoredDataset(folder)`** gives
  them back with the same batch layout, without the CT or the surfaces: this
  is for sets that must be the same every time. `example_loader` takes any of
  the three.
* An item that fails (a read from the network) is made again up to twice
  before the error is raised.

### Network, training and evaluation

`model.py`, `metrics.py` and `train.py` train a network on those batches:

```bash
# Check that the whole chain can learn: fit one example until its loss is zero.
python -m vesuvius.surface_verifier train --scrolls PHerc0172 --per-scroll 1 \
    --overfit 1 --first 54 --out runs/overfit
# Train on three scrolls and evaluate on a fourth that training never shows.
python -m vesuvius.surface_verifier train --scrolls PHerc0172 PHercParis4 PHerc0139 \
    --held-out PHerc0814 --per-scroll 2 --length 2048 --evaluation-length 256 --epochs 10 --out runs/first
```

With scans read from the network, reading the CT is what takes the time, and
the rest of an example is geometry. So the recommended way stores what is slow,
once, and makes the rest while training (`blocks.py`):

```bash
# Blocks of the segments with the scan around them: clean, one file each. Resumable; a larger --length adds blocks.
python -m vesuvius.surface_verifier blocks --scrolls PHercParis4 PHerc0172 PHerc0139 --held-out PHerc0814 \
    --per-scroll 100 --length 16000 --evaluation-length 400 --threads 6 --out stored/blocks
# Train from them without the network: any corruption, either image, any number of examples per block.
python -m vesuvius.surface_verifier train --blocks stored/blocks --image cells --length 20000 \
    --evaluation-length 512 --epochs 30 --workers 8 --out runs/cells
python -m vesuvius.surface_verifier train --blocks stored/blocks --image scale ... --out runs/scale
```

* A block file holds the block's vertices and the level-0 voxels within
  `--reach` (32) voxels of them, in bricks of 32 voxels a side: about 24 MB.
  Reading one block from a remote scan takes its chunks, 40 to 100 MB.
* `blocks --threads N` (6) draws the blocks in one process, so each segment is
  in memory once, and reads the scan and writes the files on `N` threads
  (measured: 5 to 6 GB of memory with `--opened 6` segments open at a time).
  `--workers N` uses `N` processes instead; each opens its own segments, so
  the memory grows with `N`.
* `BlockDataset` makes the examples and `BlockLoader` the training batches.
  Reading the file of a block is what takes the time (on a hard disk about one
  block a second, whatever the number of processes), so a worker makes
  `--reuse` (32) examples from a block each time it reads it, each with its own
  extension, corruption and augmentation. `--mixed` (128) examples wait in
  memory and every batch is drawn from them at random, so a batch shows several
  blocks. The blocks come in a new order each time all were used, and no
  example comes twice.
* The image values are those the segment's renderer reads from the scan
  (compared on real blocks: at most 0.0001 apart). An example that would read
  a voxel that is not stored is drawn again, so the largest corruptions are a
  little rarer (about 3 examples in 100 were outside the stored scan when
  measured).
* A block whose vertices lie where the scan is 0 (more than `--max-empty` of
  them) is not stored: some segments reach outside the scan they are paired
  with, and their examples would be images of nothing.
* `--data-root` can point to a local copy of the surfaces alone (their
  `.tifxyz` folders under the bucket's key layout): a surface is then read from
  plain files, and the scan still from the network.
* The two evaluation sets are blocks too (`seen`: other blocks of the training
  scrolls; `held_out`), spread over all their blocks. The first run with given
  `--image`, `--layers`, `--evaluation-length` and `--seed` makes their
  examples and writes them under `stored/blocks/examples/` (uint8); every
  evaluation after that reads those files.

The older ways read the CT for every example. A run can store its two
evaluation sets once and stream its training examples:

```bash
DATA="--scrolls PHercParis4 PHerc0172 PHerc0139 --held-out PHerc0814 --per-scroll 100"
CACHE="--cache-dir /path/on/a/linux/disk/surface_verifier_cache --cache-max-gb 12"
# The two evaluation sets, written once as files (--length 0: no training set).
python -m vesuvius.surface_verifier store $DATA $CACHE --length 0 --evaluation-length 512 --out stored/eval
# Training examples without end: 32 from every block read, each with its own corruption.
python -m vesuvius.surface_verifier train $DATA $CACHE --stored-evaluation stored/eval \
    --reuse 32 --places 512 --length 10000 --epochs 60 --out runs/long
```

* **`--reuse N`** makes the training set a `StreamDataset` (see `dataset.py`):
  `--places` blocks are in use at a time, each gives `N` examples with their own
  extension, corruption and augmentations, and is then replaced by a new one.
  An epoch is `--length` examples and no epoch repeats an example, so about
  `length / N` blocks are read from the CT per epoch, and the cache only needs
  room for the chunks of `--places` blocks (about 11 MB a block with 33
  layers, measured). The worker processes share the blocks they draw through
  the folder `blocks` of the run, so each opens few segments.
* **`store`** makes one example of every segment first and leaves out the
  segments that fail, then writes each set to a folder, one compressed file an
  example (about 1 MB with 33 layers of 240 × 240, stored as `uint8`: every CT
  value is rounded to a whole level; `--dtype float32` stores them as they
  are). A run that stopped goes on where it was. `train --stored-evaluation`
  reads the two evaluation sets from there and trains on the segments that
  were kept; `train --stored FOLDER` also reads its training set from there
  (`store --length N`), with no CT at all, and then repeats those `N` examples
  every epoch.

* **`CandidateNet`** gives one logit per candidate; its sigmoid is the
  probability that the candidate is **correct**: the correct candidates are
  the positive labels, the wrong ones (those a corruption moved) the negative
  labels. The layers of the slab are the
  channels of 2D convolutions (a small residual network, group normalisation);
  the network's features are averaged over the pixels of each candidate, so it
  serves both ways of drawing the image. It reads each slab with mean 0 and
  standard deviation 1 over its known pixels, and `known` and `candidate` as two
  more channels (`inputs_of`).
* **`train --every_square`** trains a network that has no candidates: it does
  not see which squares are the extension, gives a probability for every
  square that has a surface (those of the current segment too), and its loss
  is over all of them. A square a corruption moved is the negative label and
  every other square the positive one (`every_square(batch)` replaces the
  batch's `candidate` by its `known`; the option is stored in the checkpoint).
  Far fewer of its squares are negative (about 1 in 10 when measured, against
  nearly half of the candidates), so compare the two kinds of network on the
  area under the ROC curve and not on a share rejected at one threshold.
* **`train --blocks ... --anywhere`** draws the extension anywhere in the block
  and not at the end of the surface: a band (or one square's corners) with the
  current segment on both sides (`draw_extension(anywhere=True)`). Where a
  square lies in the image then says little about whether it can be wrong,
  which matters for a network trained with `--every_square`: with the
  extension at the end of the surface it can score well by finding the end of
  the surface. The evaluation examples of such a run are stored in their own
  folder (`..._anywhere`).
* **`train --blocks ... --resume`** goes on with the run written in `--out`
  after its last epoch written, up to `--epochs`; give the other arguments of
  the run again. `model.pt` holds the network and the optimizer of the last
  epoch, `history.jsonl` keeps the records of the epochs before, and the
  training loader goes on with the pass that follows
  (`BlockLoader.skip`), so a run that was stopped loses only the epoch it was
  in. `best.pt` stays the network with the lowest loss on `seen` over all the
  epochs.
* `candidates_of(cell, candidate)` lists the candidates of a batch (by example,
  then by cell number) and `labels_of(batch)` their labels in that order
  (True: correct).
* `loss_of` is the binary cross-entropy averaged over the candidates of a batch.
* **`evaluate(model, batches)`** accepts a candidate when its probability is
  above a threshold and rejects it otherwise. It gives, per candidate and per
  example (an example scores as its lowest candidate, and is correct when all
  its candidates are): the accuracy, the precision (share of accepted that are
  correct), the recall (share of correct that are accepted), the specificity
  (share of wrong that are rejected), F1, the area under the ROC curve and the
  average precision (`metrics.py`, exact with ties). It also gives the share
  of wrong candidates rejected for each kind of corruption, and the share of
  correct candidates rejected in clean and in corrupted examples. `extension`
  holds the per-candidate measures over the squares of the extension alone:
  the same as `candidate` for a normal network, and what compares a network
  trained with `--every_square` with one.
* `fit` trains and evaluates every epoch on each named loader; with `out_dir` it
  writes `history.jsonl` (one record per epoch), `model.pt` (the last epoch;
  `load` reads it) and `best.pt` (the epoch with the lowest loss on `seen`).
  `--log-every N` also prints the loss every `N` batches.
  `overfit` fits one batch and returns its loss per step.
* `datasets_of(sources, held_out, ...)` makes the three datasets of a run:
  `train`, `seen` (other draws from the scrolls trained on; they can show places
  that training shows too) and `held_out` (the scroll no training example shows).
* `train` keeps the CT chunks it reads in `~/.cache/vesuvius/surface_verifier_training`,
  at most `--cache-max-gb` of them (20 by default): the first epoch downloads
  them, the next ones read the disk. A training set whose chunks do not fit
  under the cap downloads the dropped ones again in every epoch, so check the
  free space of the disk and size the cap and `--length` together.
* The disk cache must be on a file system where several processes can share a
  SQLite database (the reader keeps one in it). On a Windows drive mounted in
  WSL (`/mnt/d/...`), worker processes fail with `database is locked`: there,
  use `--workers 0`, or put the cache on a Linux file system (`/dev/shm` is
  RAM: a cache there counts against the memory of the machine). The surfaces
  of the segments are kept in the same cache.

### Scoring a tracer's candidates

`judge.py` is what a tracer calls with a trained network:

```python
from vesuvius.surface_verifier.geometry import MeshPatch
from vesuvius.surface_verifier.judge import Judge
from vesuvius.surface_verifier.render import Renderer, RenderSettings
from vesuvius.surface_verifier.sample import Sample

judge = Judge.from_run("runs/scale")                          # the folder of a `train` run; best.pt: checkpoint="best.pt"
renderer = Renderer(volume, RenderSettings(offsets=judge.offsets))   # the layers the network was trained on
half = judge.half(spacing)                                    # vertices each way around the place to judge
patch = MeshPatch(xyz=xyz, valid=valid, scale=(1 / spacing, 1 / spacing))   # (2 * half + 1) vertices a side
sample = Sample.from_patch(patch, current, extension)         # two masks over the vertices
for (row, col), probability in judge(sample, renderer).items():
    ...                                                       # the candidate with corners (row, col) to (row + 1, col + 1)
```

* `xyz` are the vertices (rows, cols, 3) as x, y, z in voxels of the scan's level 0, in the grid the
  tracer builds, `valid` those that exist, `current` the ones already decided
  and `extension` the ones proposed. `spacing` is the distance between
  neighbouring vertices in voxels; the networks so far were trained on segments
  with 20.
* The image is centred on the middle vertex of the patch, so cut the patch
  around the place to judge. A candidate the image does not show gets no
  answer, and the answer is empty where the surface cannot be laid flat.
* The probability is that of being **correct**. The training examples had an
  extension of 1 to 4 squares next to a current segment, corrupted by `Hinge`,
  `Shift` or `Stretch`; a candidate that looks unlike those is outside what
  the network was trained on. `Stretch` leaves the squares on the sheet and is
  not detected: check the distances between vertices instead.

### Trying corruptions by hand

`corrupt` serves a local web page for applying corruptions to chosen candidates
of a sample and looking at what the network would be given:

```bash
python -m vesuvius.surface_verifier corrupt --scroll PHerc0172 --segment 20250917143559
# then open http://127.0.0.1:8765/   (--port and --host change where it is served)
```

* **The sample** is chosen by a seed, by a table row and column, or by a click on
  the map of the segment; the extension by its side, depth, ragged border, or
  one square only.
* **A corruption** (`Hinge`, `Shift`, `Stretch`, with its exact signed amount and
  `vary`) is applied to the candidates clicked in an image, or to the whole
  extension when none is chosen. Steps add up and can be removed; moving a
  slider updates the last step.
* **Three columns** show the clean example, the corrupted one, and their
  difference (corrupted minus clean). Each is the slab of layers along the
  normal, shown as one layer, as two cuts across its thickness through the
  cursor, and as a 3D volume. The 3D view can keep only the layers around the
  middle one (down to the middle layer alone), hide dark voxels, be cut open at
  the cursor, show only the candidates, and mark the middle layer.
* Both ways of drawing the image can be chosen, and so can the number of layers,
  the distance between them, and the displacement augmentation.
* The address of the page holds its whole state, so a view can be reopened.

The page is `corruption_app.html`, plain HTML and JavaScript with no outside
resource; `corruption_app.py` is its server (standard library only) and makes
the slabs with `example_of`, the code that makes training examples. It needs
the `models` extra, a browser with WebGL 2 for the 3D view, and the CT chunks:
the first read of a place downloads them. `corrupt_at(change, sample, generator,
candidates)` in `corruptions.py` is what applies a corruption to chosen
candidates, and `direction=1` or `-1` on a corruption fixes the side its amount
is drawn on.

### Looking at the network's predictions

With `--run`, the same site has a second page, `/predictions`:

```bash
python -m vesuvius.surface_verifier corrupt --scroll PHerc0172 --segment 20250917143559 --run runs/first
# then open http://127.0.0.1:8765/predictions
```

It takes examples of the run's three datasets (`train`, `seen`, `held_out`),
rebuilt as the run made them (`load_run` reads `run.json` and `model.pt`), and
shows each one twice: with the labels of its candidates (green border: correct,
red border: wrong), and with the network's score in every candidate (the
probability that it is correct, as a colour and as a number). A threshold
slider says which candidates are accepted, and the scores whose decision is
not the label are written in yellow. Above the examples are the counts over
those shown, the area under the ROC curve and the histogram of the scores of
the correct and of the wrong candidates. Examples can be all, clean, corrupted
or those with both labels, in index order or the highest loss first, and any
layer of the slab can be shown. `prediction_app.py` makes what the page shows
and `prediction_app.html` is the page.

Do not open this page while a `train` command is using the same disk cache on
a Windows drive mounted in WSL: two processes cannot share it there.

## Command line

```bash
python -m vesuvius.surface_verifier list --scroll PHerc0172
python -m vesuvius.surface_verifier info --scroll PHerc0172 --segment 20250917143559
python -m vesuvius.surface_verifier render --scroll PHerc0172 --segment 20250917143559 \
    --region 6000,6000,512,512 --offsets=-8:8:2 --cache-dir ~/vcr_cache --out renders/
python -m vesuvius.surface_verifier view --scroll PHerc0172 --segment 20250917143559   # napari, see Viewer
python -m vesuvius.surface_verifier corrupt --scroll PHerc0172 --segment 20250917143559   # web page, see Trying corruptions by hand
python -m vesuvius.surface_verifier train --scrolls PHerc0172 PHercParis4 --held-out PHerc0814 --out runs/first   # see Network, training and evaluation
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

The sample, corruption, example, dataset and web page tests skip without torch (the `models` extra).

The offline tests render a plane through a volume whose values are linear in x,
so every sampled value, layer direction, pyramid level, tile seam and hole is
checked against a closed form; the frame loop and the viewer (headless) are
checked on the same data.
