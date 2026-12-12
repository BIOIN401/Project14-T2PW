#!/bin/bash
# focus.sh <runid> <tree> <test files...>   -- one queued focused pytest, same shape as TEST-RUN.md
R=$1; T=$2; shift 2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
MAIN=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
mkdir -p C:/t/bt
exec "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh $R $R 900 C:/t/vis-runs/logs/oq/$R.json 2 C:/t/vis-runs/logs/oq/$R.log -- \
  env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 $PY $MAIN/docs/pwml_recovery_sprint/evidence/bounded_run.py \
  --label $R-inner --timeout 800 --json C:/t/vis-runs/logs/oq/$R-inner.json -- \
  $PY -u $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T \
  --pin-verdict C:/t/vis-runs/logs/oq/$R.pin.json -q --basetemp=C:/t/bt/$R "$@"
