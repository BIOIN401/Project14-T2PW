#!/bin/bash
T=C:/t/vis-runs/scratch/oq/OQ-60/oldtree
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
P=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
mkdir -p C:/t/bt
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh OQ-60-o1 OQ-60-o1 900 C:/t/vis-runs/logs/oq/OQ-60-o1.json 2 C:/t/vis-runs/logs/oq/OQ-60-o1.log -- \
  env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 $PY $P/docs/pwml_recovery_sprint/evidence/bounded_run.py \
  --label OQ-60-o1-inner --timeout 800 --json C:/t/vis-runs/logs/oq/OQ-60-o1-inner.json -- \
  $PY -u $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T \
  --pin-verdict C:/t/vis-runs/logs/oq/OQ-60-o1.pin.json -q --basetemp=C:/t/bt/OQ-60-o1 \
  tests/test_oq_60_drawing_completeness.py
