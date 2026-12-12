#!/bin/bash
# usage: run_t1.sh RUNID TREE TESTFILES...   (focused run through the queue)
R=$1; T=$2; shift 2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
mkdir -p C:/t/vis-runs/logs/oq C:/t/bt
exec "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh $R $R 1500 \
  C:/t/vis-runs/logs/oq/$R.json 2 C:/t/vis-runs/logs/oq/$R.log -- \
  env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 $PY \
  C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/docs/pwml_recovery_sprint/evidence/bounded_run.py \
  --label $R-inner --timeout 1400 --json C:/t/vis-runs/logs/oq/$R-inner.json -- \
  $PY -u $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T \
  --pin-verdict C:/t/vis-runs/logs/oq/$R.pin.json -q --basetemp=C:/t/bt/$R "$@"
