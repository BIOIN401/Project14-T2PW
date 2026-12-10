#!/bin/bash
# oq_one.sh <tree> <label> <runs-file>: the kit on this tree through the bounded wrapper, for ONE pathway at a time (a quick check while developing).
# It does NOT take the heavy lock and does NOT check free memory, so never run it beside another heavy job, and never two at once.
# The full run is oq.sh, which queues for the heavy lock. It also writes no PNGs and no HEAD.txt (oq_inner.sh does); it runs oq_run.py and nothing else.
TREE="$1"; LABEL="$2"; RUNS="$3"
MAIN=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
mkdir -p C:/t/vis-runs/logs/oq
PYTHONPATH="$TREE/src" T2PW_OFFLINE_CURATOR=1 "$MAIN/.venv/Scripts/python.exe" "$MAIN/docs/pwml_recovery_sprint/evidence/bounded_run.py" \
  --label "oqkit-$LABEL" --timeout 900 --json "C:/t/vis-runs/logs/oq/oqkit-$LABEL.json" -- \
  "$MAIN/.venv/Scripts/python.exe" -I C:/t/vis-runs/oqkit/oq_run.py "$TREE" "$LABEL" "$RUNS"
