#!/bin/bash
# Run a training command and stop it when the disk D: has less than MIN_FREE_GB free, RAM has less than MIN_RAM_GB available,
# or the run's own processes hold more than MAX_OWN_GB.
#   COMMAND=train|store guarded.sh <log file> <arguments of `python -m vesuvius.surface_verifier $COMMAND`>
MIN_FREE_GB=${MIN_FREE_GB:-40}
MIN_RAM_GB=${MIN_RAM_GB:-14}   # the user asked for 10 GB left for their own use; WSL gives memory back slowly
MAX_OWN_GB=${MAX_OWN_GB:-12}   # what the processes of this run may hold together
DISK=${DISK:-/mnt/d}
log=$1; shift
cd /mnt/d/projects/scroll-fitting/villa/vesuvius
setsid .venv/bin/python -m vesuvius.surface_verifier ${COMMAND:-train} "$@" > "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
    free=$(df -BG --output=avail $DISK | tail -1 | tr -dc 0-9)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then
        echo "STOPPED: $DISK has ${free} GB free, under ${MIN_FREE_GB}" | tee -a "$log"
        kill -TERM -- -$pid; sleep 5; kill -KILL -- -$pid 2>/dev/null
        exit 3
    fi
    ram=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    mine=$(ps -o rss= -g $pid | awk '{s += $1} END {print int(s / 1048576)}')
    if [ "$ram" -lt "$MIN_RAM_GB" ] || [ "$mine" -gt "$MAX_OWN_GB" ]; then
        echo "STOPPED: ${ram} GB of RAM available (floor ${MIN_RAM_GB}), this run uses ${mine} GB (limit ${MAX_OWN_GB})" | tee -a "$log"
        kill -TERM -- -$pid; sleep 5; kill -KILL -- -$pid 2>/dev/null
        exit 4
    fi
    sleep 5
done
wait $pid; code=$?
echo "ended with code $code; $DISK free $(df -BG --output=avail $DISK | tail -1 | tr -d ' '); "
grep -v Warn "$log" | tail -25
exit $code
