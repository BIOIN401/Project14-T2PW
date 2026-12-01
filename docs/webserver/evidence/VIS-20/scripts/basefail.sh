#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=C:/t/vis20/src T2PW_OFFLINE_CURATOR=1
cd C:/t/vis20
git stash push -q -- src/t2pw/app/reaction_evidence.py src/t2pw/vision/payload.py
echo "stashed: $(git status --porcelain | tr '\n' ' ')"
mkdir -p C:/t/vis20-work/bt
$PY -B -X utf8 docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree C:/t/vis20 -q --basetemp=C:/t/vis20-work/bt/basefail tests/test_vis20_review_view_ids.py 2>&1 | tail -12
echo "EXIT_basefail=${PIPESTATUS[0]}"
git stash pop -q
echo "restored: $(git status --porcelain | tr '\n' ' ')"
