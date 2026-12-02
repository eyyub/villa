#!/bin/bash
# Store clean blocks with the scan around them (see vesuvius.surface_verifier.blocks), in the background.
# It goes on where it stopped; it is started again after an error, but not after the guard stopped it (disk or RAM).
#   nohup ./store_blocks.sh > store_blocks.out 2>&1 &
here=/mnt/d/projects/scroll-fitting/villa/local/surface_verifier
for attempt in $(seq 1 200); do
    COMMAND=blocks MIN_FREE_GB=${MIN_FREE_GB:-300} "$here/train/guarded.sh" "$here/train/store_blocks.$attempt.log" \
        --scrolls PHercParis4 PHerc0172 PHerc0139 PHerc1667 PHerc1447 --held_out PHerc0814 --per_scroll 100 \
        --stored_evaluation ../local/surface_verifier/stored/eval_cells \
        --length ${LENGTH:-16000} --evaluation_length ${EVALUATION:-400} --threads ${THREADS:-6} --opened ${OPENED:-6} \
        --data_root /mnt/d/projects/scroll-fitting/villa/local/mirror --out ../local/surface_verifier/blocks
    code=$?
    echo "$(date '+%F %T') attempt $attempt ended with code $code"
    [ $code -eq 0 ] && exit 0
    [ $code -eq 3 ] || [ $code -eq 4 ] && exit $code
    sleep 60
done
