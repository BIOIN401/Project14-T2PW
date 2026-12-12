#!/bin/bash
# usage: focus2.sh TREE RUNID FILES...   (a focused run on any committed tree, through the queue, MINGB 2)
T=$1; shift
R=$1; shift
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
mkdir -p C:/t/vis-runs/logs/oq C:/t/bt
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh $R $R 900 \
  C:/t/vis-runs/logs/oq/$R.json 2 C:/t/vis-runs/logs/oq/$R.log -- \
  env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 $PY \
  C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/docs/pwml_recovery_sprint/evidence/bounded_run.py \
  --label $R-inner --timeout 800 --json C:/t/vis-runs/logs/oq/$R-inner.json -- \
  $PY -u $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T \
  --pin-verdict C:/t/vis-runs/logs/oq/$R.pin.json -q --basetemp=C:/t/bt/$R "$@"
