#!/bin/bash
# Starts option D with the extension anywhere when the long way-A run has ended, if the GPU has room for it.
cd "$(dirname "$0")"
until grep -q "blocks_scale_all ended with code" blocks_scale_all.out; do sleep 60; done
sleep 30
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-99999}" -gt 6500 ]; then
    echo "$(date '+%F %T') GPU memory $USED MiB in use by others: option D not started"
    exit 0
fi
echo "$(date '+%F %T') GPU memory $USED MiB: starting blocks_cells_every_anywhere"
nohup ./train_blocks.sh cells blocks_cells_every_anywhere --train_blocks 1800 --every_square --anywhere > blocks_cells_every_anywhere.out 2>&1 &
until [ -f blocks_cells_every_anywhere.log ]; do sleep 5; done
./gpu_guard.sh blocks_cells_every_anywhere
