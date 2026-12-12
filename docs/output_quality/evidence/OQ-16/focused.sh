#!/bin/bash
# usage: focused.sh TREE RUNID FILES...   (one queued hold)
T=$1; R=$2; shift 2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
PP="$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/bt/$R; mkdir -p $B
cd $T
echo "== tree $T"; echo "HEAD $(git -C $T rev-parse HEAD)"; echo "STATUS_BEGIN"; git -C $T status --porcelain; echo "STATUS_END"
$PP --basetemp=$B/a -rfE "$@" 2>&1 | tail -60
echo "EXIT_$R=${PIPESTATUS[0]}"
echo "SUITE_DONE"
