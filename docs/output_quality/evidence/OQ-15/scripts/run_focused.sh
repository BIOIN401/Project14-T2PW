#!/bin/bash
# usage: run_focused.sh TREE RUNID FILES...
T=$1; R=$2; shift 2
mkdir -p C:/t/vis-runs/logs/oq C:/t/bt
cd $T
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh oq15-$R oq15-$R 1500 \
  C:/t/vis-runs/logs/oq/oq15-$R.json 2 C:/t/vis-runs/logs/oq/oq15-$R.log -- \
  env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe -u \
  $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T \
  --pin-verdict C:/t/vis-runs/logs/oq/oq15-$R.pin.json -q --basetemp=C:/t/bt/oq15-$R "$@"
