#!/bin/bash
# VIS-19 gate chain, one heavy-lock hold: focused + related, every test_pwml_*, then suite2 (clean tree, HEAD stamped).
T=C:/t/vis19; R=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
PP="$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis19-work/bt/$R; mkdir -p $B
cd $T
echo "HEAD $(git rev-parse HEAD)"; echo "STATUS_BEGIN"; git status --porcelain; echo "STATUS_END"
run() { label=$1; shift; echo "== $label"; $PP --basetemp=$B/$label "$@" 2>&1 | tail -4; echo "EXIT_$label=${PIPESTATUS[0]}"; }
run vis19 tests/test_vis19_full_name_match.py tests/test_vis18_accurate_fallback.py
run related tests/test_map_ids.py tests/test_map_ids_name_gate.py tests/test_map_ids_mapping_lineage.py tests/test_research_mode_orchestration.py tests/test_stage_one_paper_dictionary.py tests/test_c055_rag_loop_wiring.py tests/test_orch764_class_term_not_narrowed.py tests/test_prefreeze_third_export_seam.py tests/test_c073_identity_admission.py tests/test_c122_db_first_alias.py tests/test_c081_cofactor_role_identity.py tests/test_entity_identity_contracts.py tests/test_pathbank_unknown_fallback.py
run pwml $(ls tests/test_pwml_*.py)
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/suite2.sh $T $R
echo "STATUS_AFTER_BEGIN"; git status --porcelain; echo "STATUS_AFTER_END"
echo CHAIN_DONE
