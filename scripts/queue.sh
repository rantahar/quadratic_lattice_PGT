#!/bin/bash
# Job queue: simulation runs share a fixed number of workers.
#
# A job is one line in output/queue/jobs.txt: a parameter file and the CSV
# file to write. The log goes next to the CSV with the extension .log.
# Workers take the first line, run the release binary with
# RAYON_NUM_THREADS=2, and append "<csv> exit <code>" to
# output/queue/done.txt. An empty queue is checked again every
# POLL_SECONDS, so jobs can be added while the workers run. All access to
# the queue files is under flock.
#
# Usage, from anywhere:
#   scripts/queue.sh add <params.toml> <out.csv>   add a job
#   scripts/queue.sh run [N]                       start N workers (default 6)
#                                                  in the background
#   scripts/queue.sh status                        pending, running, last done
#   scripts/queue.sh stop                          workers exit after their
#                                                  current job
#
# The release binary must be built (pixi run cargo build --release). Jobs
# started after a rebuild use the new binary.

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
QUEUE=$ROOT/output/queue
JOBS=$QUEUE/jobs.txt
RUNNING=$QUEUE/running.txt
DONE=$QUEUE/done.txt
LOCK=$QUEUE/lock
STOP=$QUEUE/stop
BINARY=$ROOT/target/release/quadratic_lattice_pgt
THREADS_PER_JOB=2
POLL_SECONDS=30

mkdir -p "$QUEUE"
touch "$JOBS" "$RUNNING" "$DONE"

# Runs the given command with the queue lock held.
locked() {
    flock "$LOCK" "$@"
}

# Appends a job line; paths are made absolute.
add() {
    local params out
    params=$(realpath "$1")
    out=$(realpath -m "$2")
    [ -f "$params" ] || { echo "no parameter file $params" >&2; exit 1; }
    mkdir -p "$(dirname "$out")"
    locked bash -c 'echo "$1 $2" >> "$3"' _ "$params" "$out" "$JOBS"
}

# Removes the first job line and prints it (nothing if the queue is empty).
pop() {
    locked bash -c 'line=$(head -n 1 "$1"); [ -n "$line" ] && sed -i 1d "$1" && echo "$line" >> "$2"; echo "$line"' \
        _ "$JOBS" "$RUNNING"
}

# Marks a job as finished with its exit code.
finish() {
    locked bash -c 'grep -vxF "$1" "$2" > "$2.tmp" || true; mv "$2.tmp" "$2"; echo "$3 exit $4" >> "$5"' \
        _ "$1" "$RUNNING" "$2" "$3" "$DONE"
}

# One worker: runs jobs until the stop file exists.
worker() {
    while [ ! -e "$STOP" ]; do
        local line
        line=$(pop)
        if [ -z "$line" ]; then
            sleep "$POLL_SECONDS"
            continue
        fi
        local params=${line%% *} out=${line#* }
        local code=0
        RAYON_NUM_THREADS=$THREADS_PER_JOB "$BINARY" -c "$params" -o "$out" > "${out%.csv}.log" 2>&1 || code=$?
        finish "$line" "$out" "$code"
    done
}

case "${1:-}" in
    add)
        [ $# -eq 3 ] || { echo "usage: $0 add <params.toml> <out.csv>" >&2; exit 1; }
        add "$2" "$3"
        ;;
    run)
        rm -f "$STOP"
        for _ in $(seq "${2:-6}"); do
            nohup "$0" worker > /dev/null 2>&1 &
        done
        ;;
    worker)
        worker
        ;;
    status)
        echo "pending: $(wc -l < "$JOBS")"
        echo "running:"
        sed 's/^/  /' "$RUNNING"
        echo "last done:"
        tail -n 5 "$DONE" | sed 's/^/  /'
        ;;
    stop)
        touch "$STOP"
        ;;
    *)
        echo "usage: $0 add|run|status|stop" >&2
        exit 1
        ;;
esac
