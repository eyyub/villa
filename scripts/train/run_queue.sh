#!/bin/bash
# Runs my trainings one after the other beside the user's job on the same GPU, and goes on with one that was stopped.
#   nohup ./run_queue.sh > run_queue.out 2>&1 &
# A training starts only when the GPU has room (3 readings under ROOM MiB); gpu_guard.sh stops it when the GPU gets full;
# it is then started again with --resume when there is room again, until model.pt holds its last epoch.
cd "$(dirname "$0")"
PY=/mnt/d/projects/scroll-fitting/villa/vesuvius/.venv/bin/python
ROOM=${ROOM:-6500}

epochs_of() {  # the last epoch written of a run
    CUDA_VISIBLE_DEVICES= $PY -c "
import sys, torch, pathlib
p = pathlib.Path(sys.argv[1]) / 'model.pt'
print(torch.load(p, map_location='cpu', weights_only=False).get('epoch', 0) if p.exists() else 0)" "$1" 2>/dev/null || echo 0
}

room() {  # true when 3 readings 20 s apart are all under ROOM
    for _ in 1 2 3; do
        USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "${USED:-99999}" -gt "$ROOM" ] && return 1
        sleep 20
    done
}

one() {  # one <cells|scale> <run name> <epochs> [more arguments of train]
    local image=$1 name=$2 epochs=$3 last=-1 same=0; shift 3
    while :; do
        local done_=$(epochs_of "$name")
        if [ "$done_" -ge "$epochs" ]; then echo "$(date '+%F %T') $name: all $epochs epochs written"; return; fi
        if [ "$done_" = "$last" ]; then same=$((same + 1)); else same=0; fi
        if [ "$same" -ge 5 ]; then echo "$(date '+%F %T') $name: 5 starts without a new epoch, given up"; return; fi
        last=$done_
        until room; do sleep 120; done
        echo "$(date '+%F %T') $name: starting after epoch $done_ of $epochs (GPU $USED MiB)"
        [ -f "$name.log" ] && cat "$name.log" >> "$name.before.log"
        : > "$name.out"
        ./train_blocks.sh "$image" "$name" --epochs "$epochs" --resume "$@" >> "$name.out" 2>&1 &
        until [ -f "$name.log" ] && [ "$(stat -c %Y "$name.log")" -ge "$(( $(date +%s) - 60 ))" ]; do sleep 5; done
        ./gpu_guard.sh "$name" >> gpu_guard.out
        wait
        tail -1 "$name.out"
        sleep 60
    done
}

one scale blocks_scale_all 60
one cells blocks_cells_every_anywhere 20 --train_blocks 1800 --every_square --anywhere
echo "$(date '+%F %T') queue ended"
