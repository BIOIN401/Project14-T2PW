#!/bin/bash
# usage: fixq.sh RUNID TREE OUT  (through the queue, MINGB 2)
R=$1; T=$2; O=$3
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
BR=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/docs/pwml_recovery_sprint/evidence/bounded_run.py
L=C:/t/vis-runs/logs/oq
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh $R $R 900 $L/$R.json 2 $L/$R.log -- \
  env PYTHONPATH=$T/src $PY $BR --label $R-inner --timeout 800 --json $L/$R-inner.json -- \
  $PY -X utf8 C:/t/vis-runs/scratch/oq/OQ-41/fixture_on.py $T $O
