#!/bin/bash
# VIS-18 gate chain in ONE heavy-lock hold: wider focused set (VIS-13 selection + VIS-18/17/15/16 + map_ids + SBML),
# then suite2 on the clean tree. usage: chain18.sh TAG
T=C:/t/vis18; TAG=$1; R=vis18-$TAG
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
PP="$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis-runs/bt/$R-focused; mkdir -p $B
cd $T
echo "HEAD $(git -C $T rev-parse HEAD)"; echo "STATUS_BEGIN"; git -C $T status --porcelain; echo "STATUS_END"
run() { label=$1; shift; echo "== $label"; $PP --basetemp=$B/$label "$@" 2>&1 | tail -25; echo "EXIT_$label=${PIPESTATUS[0]}"; }
run vis tests/test_vis18_accurate_fallback.py tests/test_sbml_vis17_id_guards.py tests/test_clean_model_sbml.py tests/test_sbml_render_pathwhiz_like.py tests/test_process_normalizer.py tests/test_db_resolver_primitives.py tests/test_db_candidate_species_evidence.py
run pwml $(ls tests/test_pwml_*.py)
run render $(ls tests/test_render_*.py)
run fpw tests/test_final_payload_writer_fixes.py
run corpus tests/test_orch768_replay_corpus.py tests/test_orch772_pwml_coverage.py tests/test_orch772b_*.py tests/test_orch774s_*.py
run enrich tests/test_enrich_entities_promotion.py tests/test_enrich_entities_concurrency.py tests/test_identity_evidence_hydration.py tests/test_identity_hydration_regression.py tests/test_pathbank_unknown_fallback.py tests/test_map_ids.py tests/test_map_ids_name_gate.py
run eqfix tests/test_equivalence_second_fixture.py tests/test_canonical_biological_equivalence.py
git -C $T checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "== suite2"; "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/suite2.sh $T $R
git -C $T checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "STATUS_AFTER"; git -C $T status --porcelain
echo "CHAIN18_DONE"
