#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
D=C:/t/vis-runs/scratch/sm-r2/vis37/p1a-fix
export T2PW_OFFLINE_CURATOR=1
cd C:/t/vr2-37
PYTHONPATH=C:/t/vr2-37/src $PY -I $D/regen9.py C:/t/vr2-37/src $D/after9 2>&1 | tail -60
echo "REGEN_EXIT=${PIPESTATUS[0]}"
$PY -I $D/compare9.py C:/t/vis-runs/scratch/sm-r2/base9 $D/after9 $D/identity_54.md 2>&1 | tail -60
PYTHONPATH=C:/t/vr2-37/src $PY -I $D/biotin_proof.py C:/t/vr2-37/src $D/out/biotin_proof.json 2>&1 | tail -150
echo "BIOTIN_EXIT=${PIPESTATUS[0]}"
cd C:/t/vr2-37
PYTHONPATH=C:/t/vr2-37/src $PY -I -c "pass" >/dev/null 2>&1
bash C:/t/vis-runs/focused_tree.sh C:/t/vr2-37 sm-r2/vis37-t4 tests/test_vision_drawing_model.py tests/test_vis37_sbml_repeated_rows.py tests/test_vision_generate.py tests/test_vision_web.py tests/test_vision_diagram.py tests/test_vision_labels.py tests/test_vision_layout.py tests/test_vision_side.py tests/test_clean_model_sbml.py tests/test_vis30_sbml_export.py tests/test_vision_checks.py tests/test_clean_model_kgml.py tests/test_web_app.py tests/test_web_postrun.py tests/test_web_diagram_viewer.py tests/test_web_review_reasons.py tests/test_web_svg_result.py tests/test_web_browser_fixes.py tests/test_web_design_system.py tests/test_web_jobs.py
