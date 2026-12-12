#!/bin/bash
# usage: suite.sh TREE RUNID   -- post-merge suites for vision/main, run inside ONE heavy-lock hold (via queue.sh/bw.sh).
# SMOKE 511, golden-seam 2/8/4/24, the 3 equivalence files each alone, then all vision tests.
T=$1; R=$2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
PP="$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis-runs/bt/$R; mkdir -p $B
cd $T
run() { label=$1; shift; echo "== $label"; $PP --basetemp=$B/$label "$@" 2>&1 | tail -4; echo "EXIT_$label=${PIPESTATUS[0]}"; }
run g-batch tests/test_batch_driver_seam_golden.py
run g-stage8 tests/test_streamlit_stage8_export_contract.py
run g-quar tests/test_streamlit_quarantine_boundary.py
run eq-run tests/test_equivalence_run_pathway.py
run eq-app tests/test_equivalence_app_vs_service.py
run eq-default tests/test_equivalence_default_path.py
echo "SUITE_DONE"
