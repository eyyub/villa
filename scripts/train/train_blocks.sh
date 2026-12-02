#!/bin/bash
# One training run on the stored blocks: train_blocks.sh <cells|scale> <name of the run> [more arguments of `train`]
#   nohup ./train_blocks.sh cells blocks_cells > blocks_cells.out 2>&1 &
here=/mnt/d/projects/scroll-fitting/villa/local/surface_verifier
image=$1; name=$2; shift 2
COMMAND=train MIN_FREE_GB=${MIN_FREE_GB:-200} MAX_OWN_GB=${MAX_OWN_GB:-11} "$here/train/guarded.sh" "$here/train/$name.log" \
    --blocks ../local/surface_verifier/blocks --image "$image" --length 8000 --evaluation_length 512 --reuse 32 --mixed 128 \
    --epochs 20 --batch-size 16 --lr 3e-4 --workers 5 --log-every 25 --out "../local/surface_verifier/train/$name" "$@"
code=$?
echo "$(date '+%F %T') $name ended with code $code"
