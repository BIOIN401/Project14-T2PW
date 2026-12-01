#!/bin/bash
# VIS-19 focused tests. usage: focused.sh LABEL [pytest files...]
L=$1; shift
T=C:/t/vis19
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
mkdir -p C:/t/vis19-work/bt
cd $T
echo "HEAD $(git rev-parse HEAD)"
$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q --basetemp=C:/t/vis19-work/bt/$L "$@" 2>&1 | tail -150
echo "EXIT_$L=${PIPESTATUS[0]}"
