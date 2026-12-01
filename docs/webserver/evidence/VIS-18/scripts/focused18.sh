#!/bin/bash
# VIS-18 focused tests (one heavy-lock hold). usage: focused18.sh TAG [tests...]
T=C:/t/vis18; TAG=$1; shift
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis18-work/bt/$TAG; mkdir -p $B; cd $T
echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | grep -v '^??' | wc -l)"
TESTS="$@"; [ -z "$TESTS" ] && TESTS="tests/test_vis18_accurate_fallback.py"
$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q --basetemp=$B/f $TESTS 2>&1 | tail -40
echo "EXIT_focused=${PIPESTATUS[0]}"
