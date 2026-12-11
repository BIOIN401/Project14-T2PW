#!/bin/bash
# usage: run.sh <runid> <tree> <test files...>   (one queued, bounded, pinned pytest run of <tree>)
ID=$1
TREE=$2
shift 2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
mkdir -p C:/t/bt C:/t/vis-runs/logs/oq
cd "$TREE" || exit 3
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh "$ID" "$ID" 900 C:/t/vis-runs/logs/oq/$ID.json 2 C:/t/vis-runs/logs/oq/$ID.log -- env PYTHONPATH=$TREE/src T2PW_OFFLINE_CURATOR=1 $PY C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/docs/pwml_recovery_sprint/evidence/bounded_run.py --label $ID-inner --timeout 800 --json C:/t/vis-runs/logs/oq/$ID-inner.json -- $PY -u $TREE/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $TREE --pin-verdict C:/t/vis-runs/logs/oq/$ID.pin.json -q --basetemp=C:/t/bt/$ID "$@"
echo "RUN_SH_EXIT=$?"
