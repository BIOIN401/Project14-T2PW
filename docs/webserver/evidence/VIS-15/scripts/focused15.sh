#!/bin/bash
# VIS-15 focused gate. usage: focused15.sh RUNID [eqtail]
T=C:/t/vis15; R=vis15-focused-$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
PP="$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis-runs/bt/$R; mkdir -p $B
cd $T
echo "HEAD $(git -C $T rev-parse HEAD)"; echo "STATUS_BEGIN"; git -C $T status --porcelain; echo "STATUS_END"
run() { label=$1; n=$2; shift 2; echo "== $label"; $PP --basetemp=$B/$label "$@" 2>&1 | tail -$n; echo "EXIT_$label=${PIPESTATUS[0]}"; }
run vis15 15 tests/test_pwml_vis15_kegg_sid.py
run pwml 15 $(ls tests/test_pwml_*.py)
run render 6 $(ls tests/test_render_*.py)
run fpw 6 tests/test_final_payload_writer_fixes.py
run corpus 6 tests/test_orch768_replay_corpus.py tests/test_orch772_pwml_coverage.py tests/test_orch772b_*.py tests/test_orch774s_*.py
run enrich 6 tests/test_enrich_entities_promotion.py tests/test_enrich_entities_concurrency.py tests/test_identity_evidence_hydration.py tests/test_identity_hydration_regression.py tests/test_pathbank_unknown_fallback.py tests/test_map_ids.py tests/test_map_ids_name_gate.py
run eq2 ${2:-8} tests/test_equivalence_second_fixture.py tests/test_canonical_biological_equivalence.py
run eqapp ${2:-8} tests/test_equivalence_app_vs_service.py
run eqdef ${2:-8} tests/test_equivalence_default_path.py
git -C $T checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "FOCUSED_DONE"
