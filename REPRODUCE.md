# Surface verifier: how to reproduce the work on another computer

Written 2026-12-01 on the Windows PC (WSL), for following up from a Mac.
Nothing below was run on macOS: the macOS steps are marked "not tested".

## What is where

| What | Where |
|---|---|
| Code, tests, README of the package | branch `surface-verifier-data` of the fork `eyyub/villa`, folder `vesuvius/src/vesuvius/surface_verifier/` and `vesuvius/tests/surface_verifier/` |
| How every command works | `vesuvius/src/vesuvius/surface_verifier/README.md` on that branch |
| Decisions, concerns, measurements | the Claude Doc "Surface verifier: decisions and open concerns" (on claude.ai, same account) |
| Working scripts (run queue, guards, measuring scripts) | `scripts/` here (branch `surface-verifier-work` of the fork); on the PC they are in `villa/local/surface_verifier/train` and `.../dataset` |
| Trained networks with their records | `runs/` here |
| Stored blocks for training (334 GB) | only on the PC: `D:\projects\scroll-fitting\villa\local\surface_verifier\blocks` |
| Stored evaluation examples (3.5 GB) | only on the PC: `.../blocks/examples` |

The branch has 5 commits on top of `ScrollPrize/villa` `main` at `9c1afbb1b`:

    78025e28d open segments, render them exactly, and view them in napari
    cf17f5e09 make training examples with a corrupted extension and a label per candidate
    7b9b3b3db a local web page to apply corruptions to chosen candidates and see the slabs
    322754e1c train a network that scores candidates, from stored blocks, and let a tracer call it
    9eb97c051 go on with a stopped training run, and leave a block that gives no example

Nothing outside `vesuvius/` was changed. The only dependency change is one line
in `vesuvius/pyproject.toml` (in the first commits). `vesuvius/uv.lock` was left
as it is upstream.

## Set up (macOS: not tested)

The package needs Python 3.14, `torch`, `torchvision`, `scipy`, and the monorepo
package `vc_reader` (C++ with Python bindings). On the PC the environment is
`vesuvius/.venv`, made with `uv`.

    git clone https://github.com/eyyub/villa && cd villa
    git checkout surface-verifier-data
    cd vesuvius
    uv sync --extra models --extra gui

`vesuvius/README.md` ("monorepo development") lists what `uv sync --extra models`
builds from C++ source and what must be installed first (Qt6 from Homebrew, the
build tools of `volume-cartographer`). If the build of `volume-cartographer`
fails on the Mac, the README gives
`uv sync --frozen --extra models --no-install-package volume-cartographer`;
the surface verifier does not import `volume-cartographer`, but it does import
`vc_reader`.

Check the set-up with the tests (about 10 minutes on the PC's CPU):

    cd vesuvius
    python -m pytest tests/surface_verifier -q

On the PC all of them passed before the last commit (145 before `322754e1c`,
then 20 in the two files changed by `9eb97c051`).

## Score candidates with a trained network (no training data needed)

    from vesuvius.surface_verifier.judge import Judge
    judge = Judge.from_run("<work>/runs/blocks_scale_all", checkpoint="best.pt")

`<work>` is a checkout of the branch `surface-verifier-work`, next to the code:

    git worktree add ../villa-work surface-verifier-work      # from the villa clone; <work> is then ../villa-work

The README section "Scoring a tracer's candidates" gives the rest (how to build
the sample and the renderer). On a Mac the network runs on the CPU; one call
took 0.15 s on the PC's CPU.

`Judge.from_run` and the predictions page read `run.json`, which holds the PC's
path of the block store (`"blocks"`). `Judge` does not open it. The predictions
page (`corrupt --run <run folder>`) does: it needs the stored evaluation
examples, so it works only where a block store exists.

## The runs

All with 33 layers 1 voxel apart, batch 16, learning rate 3e-4, 8,000 examples
an epoch, 32 examples made from each block read, seed 0, PHerc0814 held out.
Training scrolls: PHercParis4, PHerc0172, PHerc0139, PHerc1667, PHerc1447.

| Run (folder in `runs/`) | Image | Blocks | Epochs | Other | `held_out` AUROC |
|---|---|---|---|---|---|
| `blocks_cells` | way C (`cells`) | 1,800 | 20 | | 0.687 |
| `blocks_scale` | way A (`scale`) | 1,800 | 20 | | 0.734 |
| `blocks_cells_every` | way C | 1,800 | 20 | `--every_square` (option D) | 0.667 on the squares of the extension |
| `blocks_cells_every_anywhere` | way C | 1,800 | 20 | `--every_square --anywhere` | 0.753 on the squares of the extension, on its own evaluation set |
| `blocks_scale_all` | way A | 13,919 | 60 | | 0.790 (`best.pt`, epoch 59: 0.793) |

`history.jsonl` of each run holds every epoch's measures; the `.log` files are
the training logs (`.before.log`: the parts before a restart).

## Make a block store

A block store holds clean blocks of the surfaces with the scan around them, so
that training does not download. The store on the PC was made with
`scripts/train/store_blocks.sh`, which runs:

    python -m vesuvius.surface_verifier blocks \
        --scrolls PHercParis4 PHerc0172 PHerc0139 PHerc1667 PHerc1447 --held_out PHerc0814 --per_scroll 100 \
        --length 16000 --evaluation_length 400 --threads 6 --opened 6 \
        --out <folder of the store>

- It downloads from the open data bucket. A run that stopped goes on where it was.
- On the PC `--data_root .../local/mirror` pointed to a 3.6 GB local copy of the
  surfaces alone; without it they are read from the bucket.
- 16,000 blocks were asked for; 13,919 were stored (2,081 were skipped because
  the scan held nothing there). One block is about 24 MB: 334 GB in all.
- A small store for a Mac: `--length 2000` is about 45 GB; `--length 300` about 7 GB.
- The stored evaluation examples (`<store>/examples/...`) are made by the first
  training run that needs them.

## Train

One run (what `scripts/train/train_blocks.sh <cells|scale> <name> [more]` runs):

    python -m vesuvius.surface_verifier train --blocks <store> --image scale \
        --length 8000 --evaluation_length 512 --reuse 32 --mixed 128 \
        --epochs 60 --batch-size 16 --lr 3e-4 --workers 5 --log-every 25 --out <run folder>

- `--train_blocks 1800` takes the first 1,800 blocks; `--every_square` is option D;
  `--anywhere` draws the extension anywhere in the block.
- `--resume` goes on with the run in `--out` after its last epoch written.
- The scripts in `scripts/train` hold the PC's paths (`/mnt/d/projects/scroll-fitting/villa/...`):
  change them before use.
- `guarded.sh` stops a run when the disk or the RAM gets low; `gpu_guard.sh`
  stops it when the GPU gets full or its log stops moving; `run_queue.sh` runs
  trainings one after the other and restarts a stopped one with `--resume`.
  These were written for the PC, where another job shares the GPU.
- On the PC (12 GB GPU shared with another job) a way-A epoch took about 6
  minutes. Training on a Mac was not tried.

## Measure

    python scripts/train/per_kind.py <store>/examples/cells_33x1_512_seed0 <run>/model.pt ...     # by kind of corruption (uses cuda)
    python scripts/train/by_amount.py <store>/examples/scale_33x1_512_seed0 <run>/best.pt cpu     # by kind and size

## Things found the hard way

- A stopped training must be stopped with all its worker processes (the process
  group), or the workers stay alive with about 1.2 GB each.
- Stretch cannot be seen in the image (it stays on the correct sheet): the
  network does not learn it, and it caps the overall AUROC near 0.83 for the
  1,800-block runs.
- With the same number of epochs, 13,919 blocks gave the same score as 1,800;
  the gain of the long run came from more epochs.
- Open questions and proposals are at the end of the Claude Doc.
