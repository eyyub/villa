#!/bin/bash
# The real training run of way C: examples streamed from the scans by ONE data process (it alone opens surfaces and the
# scan cache on D:; its threads download the coming blocks), evaluation on the two stored sets of stored/eval_cells.
# RAM: about 4 GB in the data process plus about 2.5 GB in the training process; guarded.sh stops the run above 12 GB.
# The evaluation sets were written once with:
#   python -m vesuvius.surface_verifier store $DATA --length 0 --evaluation-length 512 --workers 0 --out ../local/surface_verifier/stored/eval_cells
cd "$(dirname "$0")"
L=/mnt/d/projects/scroll-fitting/villa/local/surface_verifier
DATA="--scrolls PHercParis4 PHerc0172 PHerc0139 PHerc1667 PHerc1447 --held-out PHerc0814 --per-scroll 100 --image cells"
CACHE="--cache-dir /mnt/d/projects/scroll-fitting/villa/local/cache/vesuvius/surface_verifier_training --cache-max-gb 20 --memory-cache-gb 0.25"
MIN_FREE_GB=30 ./guarded.sh $L/train/real_cells.log $DATA $CACHE --stored-evaluation ../local/surface_verifier/stored/eval_cells \
    --reuse 32 --places 512 --ahead 512 --opened 64 --workers 1 --length 10000 --epochs 60 --batch-size 16 --log-every 2 \
    --out ../local/surface_verifier/train/real_cells > $L/train/real_cells.end 2>&1
