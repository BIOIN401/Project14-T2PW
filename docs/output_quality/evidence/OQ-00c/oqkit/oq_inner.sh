#!/bin/bash
# inner step of oq.sh (runs inside the queue wrapper): the checks, the PNGs, the summary. usage: oq_inner.sh <tree> <label> <runs-file>
set -e
TREE=$1; LABEL=$2; RUNS=$3
OUT=C:/t/vis-runs/out/oq/$LABEL
export PYTHONPATH=$TREE/src T2PW_OFFLINE_CURATOR=1
MAIN=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
mkdir -p "$OUT"
{ echo "tree: $TREE"; echo "sha: $(git -C "$TREE" rev-parse HEAD)"; echo "runs: $RUNS"; echo "--- git status --porcelain"; git -C "$TREE" status --porcelain; } > "$OUT/HEAD.txt"
{ REFT=${OQ_REF_TREE:-$TREE}; echo "--- references (sha256 of the file with LF line ends = the committed file): $REFT/docs/output_quality/reference (git HEAD: $(git -C "$REFT/docs/output_quality/reference" rev-parse HEAD 2>/dev/null || echo none))"; for f in "$REFT"/docs/output_quality/reference/*.json; do [ -f "$f" ] && echo "$(tr -d '\r' < "$f" | sha256sum | cut -c1-64)  $(basename "$f")"; done; true; } >> "$OUT/HEAD.txt"
RC=0
$MAIN/.venv/Scripts/python.exe -I C:/t/vis-runs/oqkit/oq_run.py "$TREE" "$LABEL" "$RUNS" || RC=$?   # a pathway that fails has its error.txt; the rest still get PNGs and the table
C:/t/e2e3-venv/Scripts/python.exe C:/t/vis-runs/oqkit/oq_shoot.py "$OUT" || echo "PNG step failed (the SVGs are in place)"
$MAIN/.venv/Scripts/python.exe C:/t/vis-runs/oqkit/oq_summary.py "$LABEL" > /dev/null
exit $RC
