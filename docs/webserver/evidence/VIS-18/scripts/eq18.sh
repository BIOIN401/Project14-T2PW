#!/bin/bash
# equivalence files, each in its own process. usage: eq18.sh TAG
T=C:/t/vis18; TAG=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis18-work/bt/$TAG; mkdir -p $B; cd $T
echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | grep -v '^??' | wc -l)"
for f in test_equivalence_second_fixture test_equivalence_run_pathway test_equivalence_app_vs_service test_equivalence_default_path test_orch768_replay_corpus test_canonical_biological_equivalence; do
  echo "== $f"; $PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q --basetemp=$B/$f tests/$f.py 2>&1 | tail -6; echo "EXIT_$f=${PIPESTATUS[0]}"
done
git -C $T checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
