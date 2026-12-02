#!/bin/bash
# Write training examples (image way C) next to the stored evaluation sets, in the background, one data process.
# It goes on where it stopped; it is started again after an error, but not after the guard stopped it (disk or RAM).
#   nohup ./store_train_cells.sh > store_train_cells.out 2>&1 &
here=/mnt/d/projects/scroll-fitting/villa/local/surface_verifier
for attempt in $(seq 1 200); do
    COMMAND=store MIN_FREE_GB=${MIN_FREE_GB:-300} "$here/train/guarded.sh" "$here/train/store_train_cells.$attempt.log" \
        --scrolls PHercParis4 PHerc0172 PHerc0139 PHerc1667 PHerc1447 --held_out PHerc0814 --per_scroll 100 --image cells \
        --stored_evaluation ../local/surface_verifier/stored/eval_cells --evaluation_length 512 \
        --length ${LENGTH:-300000} --reuse 16 --places 1 --ahead ${AHEAD:-64} --opened 96 --workers 0 --memory_cache_gb 0.25 \
        --cache_dir /mnt/d/projects/scroll-fitting/villa/local/cache/vesuvius/surface_verifier_training --cache_max_gb 100 \
        --data_root /mnt/d/projects/scroll-fitting/villa/local/mirror --out ../local/surface_verifier/stored/eval_cells
    code=$?
    echo "$(date '+%F %T') attempt $attempt ended with code $code"
    [ $code -eq 0 ] && exit 0
    [ $code -eq 3 ] || [ $code -eq 4 ] && exit $code
    sleep 60
done
