#!/bin/bash
# VIS-13 dev loop: the new test file + VIS-9 + enrichment tests. usage: dev13.sh RUNID
T=C:/t/vis13; R=vis13-dev-$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
PP="$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis-runs/bt/$R; mkdir -p $B
cd $T
echo "HEAD $(git -C $T rev-parse HEAD)"
run() { label=$1; shift; echo "== $label"; $PP --basetemp=$B/$label "$@" 2>&1 | tail -30; echo "EXIT_$label=${PIPESTATUS[0]}"; }
run new tests/test_pwml_vis13_mapping_ids.py tests/test_pwml_vis9_pwc_id.py
run enrich tests/test_enrich_entities_promotion.py tests/test_enrich_entities_concurrency.py tests/test_identity_evidence_hydration.py tests/test_identity_hydration_regression.py tests/test_pathbank_unknown_fallback.py
git -C $T checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "DEV_DONE"
