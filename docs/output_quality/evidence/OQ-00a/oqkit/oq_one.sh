#!/bin/bash
# oq_one.sh <tree> <label> <runs-file>: the kit on this tree without the heavy lock, through the bounded wrapper (a quick run of one or two pathways).
# The full run is oq.sh, which queues for the heavy lock.
TREE="$1"; LABEL="$2"; RUNS="$3"
MAIN=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
mkdir -p C:/t/vis-runs/logs/oq
PYTHONPATH="$TREE/src" T2PW_OFFLINE_CURATOR=1 "$MAIN/.venv/Scripts/python.exe" "$MAIN/docs/pwml_recovery_sprint/evidence/bounded_run.py" \
  --label "oqkit-$LABEL" --timeout 900 --json "C:/t/vis-runs/logs/oq/oqkit-$LABEL.json" -- \
  "$MAIN/.venv/Scripts/python.exe" -I C:/t/vis-runs/oqkit/oq_run.py "$TREE" "$LABEL" "$RUNS"
