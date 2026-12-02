#!/bin/bash
# Stops my training when the GPU gets full or the training stops moving, so that the user's own job on the same GPU keeps its memory.
# gpu_guard.sh <run name> [limit in MiB] [seconds without a log line]
# Measured 2026-11-28: at 11.4 GB of 12.3 GB used, everything on the GPU stalled without an error.
RUN=$1; LIMIT=${2:-10500}; STILL=${3:-900}
while ! grep -q "ended with code" "$RUN.out"; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    AGE=$(( $(date +%s) - $(stat -c %Y "$RUN.log" 2>/dev/null || date +%s) ))
    if [ "${USED:-0}" -gt "$LIMIT" ] || [ "$AGE" -gt "$STILL" ]; then
        echo "$(date '+%F %T') GPU memory $USED MiB (limit $LIMIT), last log line $AGE s ago (limit $STILL): stopping $RUN"
        # The whole process group (guarded.sh starts the training with setsid): a kill of the training alone leaves its
        # worker processes alive with about 1.2 GB each (found 2026-11-30: 8 stopped trainings had left 40 GB held).
        for pid in $(pgrep -f "vesuvius.surface_verifier [t]rain --blocks"); do kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid"; done
        sleep 10
        for pid in $(pgrep -f "vesuvius.surface_verifier [t]rain --blocks"); do kill -KILL -- -"$pid" 2>/dev/null; done
        break
    fi
    sleep 20
done
echo "$(date '+%F %T') gpu guard of $RUN ended"
