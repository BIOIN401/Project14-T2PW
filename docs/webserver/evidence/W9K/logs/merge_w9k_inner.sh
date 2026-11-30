#!/bin/bash
# Gates on the W11 merge f8fab2d8 + ws/W9K-docker-kit bd6aa71e (C:/t/merge-w11): SMOKE + the new glue test + web.
T=C:/t/merge-w11
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
B=C:/t/vis-runs/bt/merge-w9k; mkdir -p $B
echo "HEAD $(git -C $T rev-parse HEAD)"; echo STATUS_BEGIN; git -C $T status --porcelain; echo STATUS_END
cd $T
run() { label=$1; shift; echo "== $label"; timeout 1200 env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 $PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q -rf --basetemp=$B/$label "$@" 2>&1 | grep -E "^FAILED|passed|failed|error"; echo "EXIT_$label=${PIPESTATUS[0]}"; }
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/suite2.sh $T merge-w9k
run glue tests/test_web_container_glue.py
echo MERGE_W9K_DONE
