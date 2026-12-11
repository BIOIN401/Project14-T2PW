#!/bin/bash
# usage: focused.sh TREE RUNID  -- focused files for OQ-17 plus the four golden-seam files, one pytest each group.
T=$1; R=$2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
PP="$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/bt/$R; mkdir -p $B
cd $T
echo "== tree $T"; echo "HEAD $(git -C $T rev-parse HEAD)"; echo "STATUS_BEGIN"; git -C $T status --porcelain; echo "STATUS_END"
run() { label=$1; shift; echo "== $label"; $PP --basetemp=$B/$label "$@" 2>&1 | tail -6; echo "EXIT_$label=${PIPESTATUS[0]}"; }
F="tests/test_oq_14_abbreviations.py tests/test_vis19_full_name_match.py tests/test_oq_15_refused_ids.py tests/test_vis18_accurate_fallback.py"
if [ -f tests/test_oq_17_long_form_word_count.py ]; then F="$F tests/test_oq_17_long_form_word_count.py"; fi
run focused $F
run g-batch tests/test_batch_driver_seam_golden.py
run g-c011 tests/test_c011_freeze_seam_golden_equivalence.py
run g-stage8 tests/test_streamlit_stage8_export_contract.py
run g-quar tests/test_streamlit_quarantine_boundary.py
echo "FOCUSED_DONE"
