#!/bin/bash
# Run a batch file P rows at a time from a frozen worktree: par.sh <batch.txt> <out dir W> <worktree> [P]
# The request wait is per process, so it is P x 0.34 s: the combined rate per host stays at one process's default.
B=$1; W=$2; WT=$3; P=${4:-4}
mkdir -p "$W/runs"
T=${PAR_TOTAL:-$P}  # all par.sh processes running at once, so two batches side by side keep the combined rate
export SLIM_HTTP_INTERVAL=$(awk "BEGIN{print 0.34*$T}")
echo "$(date +%H:%M) par start $(basename $B) P=$P interval=$SLIM_HTTP_INTERVAL code=$(git -C $WT rev-parse --short HEAD)"
grep -v '^\s*$' "$B" | xargs -d '\n' -n 1 -P "$P" bash C:/t/fast/row.sh "$W" "$WT"
echo "$(date +%H:%M) ALL_DONE exit $?"
