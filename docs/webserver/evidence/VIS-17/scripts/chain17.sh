#!/bin/bash
# VIS-17: focused tests + suite2 in one heavy-lock hold. usage: chain17.sh TAG
T=C:/t/vis17; TAG=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
B=C:/t/vis17-work/bt/$TAG; mkdir -p $B; cd $T
echo "HEAD $(git rev-parse HEAD)"
echo "== focused"
$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q --basetemp=$B/focused tests/test_sbml_vis17_id_guards.py tests/test_pwml_vis13_mapping_ids.py tests/test_pwml_vis15_kegg_sid.py tests/test_pwml_vis16_curated_short_names.py tests/test_pwml_writer.py tests/test_clean_model_sbml.py tests/test_sbml_render_pathwhiz_like.py 2>&1 | tail -5
echo "EXIT_focused=${PIPESTATUS[0]}"
echo "== process_normalizer"
$PY $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T -q --basetemp=$B/pn tests/test_process_normalizer.py 2>&1 | tail -4
echo "EXIT_pn=${PIPESTATUS[0]}"
echo "== suite2"; "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/suite2.sh $T vis17-$TAG
echo "CHAIN17_DONE"
