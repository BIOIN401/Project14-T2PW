#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=C:/t/vis20/src T2PW_OFFLINE_CURATOR=1
cd C:/t/vis20
$PY -B -X utf8 docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree C:/t/vis20 -q --basetemp=C:/t/vis20-work/bt/focused tests/test_vis20_review_view_ids.py tests/test_vis18_accurate_fallback.py tests/test_reaction_evidence.py tests/test_reaction_evidence_app_hook.py tests/test_reaction_evidence_view.py tests/test_vision_payload.py 2>&1 | tail -15
echo "EXIT_focused=${PIPESTATUS[0]}"
