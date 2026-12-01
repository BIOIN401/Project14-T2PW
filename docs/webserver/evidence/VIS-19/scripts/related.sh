#!/bin/bash
# VIS-19: the "related" set with failure detail, on a given tree. usage: related.sh TREE LABEL
T=$1; L=$2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
mkdir -p C:/t/vis19-work/bt
cd $T
echo "HEAD $(git rev-parse HEAD)"
$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q -rf --basetemp=C:/t/vis19-work/bt/$L tests/test_map_ids.py tests/test_map_ids_name_gate.py tests/test_map_ids_mapping_lineage.py tests/test_research_mode_orchestration.py tests/test_stage_one_paper_dictionary.py tests/test_c055_rag_loop_wiring.py tests/test_orch764_class_term_not_narrowed.py tests/test_prefreeze_third_export_seam.py tests/test_c073_identity_admission.py tests/test_c122_db_first_alias.py tests/test_c081_cofactor_role_identity.py tests/test_entity_identity_contracts.py tests/test_pathbank_unknown_fallback.py 2>&1 | grep -E "^FAILED|passed|failed|^E " | head -40
echo "EXIT_$L=${PIPESTATUS[0]}"
