#!/bin/bash
# VIS-44 chain: proofs (vis44-p1), then the focused list on the committed HEAD (vis44-t2). Run by SM-R2.
B="C:/Program Files/Git/bin/bash.exe"
L=C:/t/vis-runs/logs/sm-r2
cd C:/t/vr2-44
echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
"$B" C:/t/vis-runs/queue.sh sm-r2-vis44 vis44-p1 3000 $L/vis44-p1.json 2 $L/vis44-p1.log -- "$B" C:/t/vis-runs/scratch/sm-r2/vis44/proofs.sh
"$B" C:/t/vis-runs/queue.sh sm-r2-vis44 vis44-t2 3000 $L/vis44-t2.json 2 $L/vis44-t2.log -- "$B" C:/t/vis-runs/focused_tree.sh C:/t/vr2-44 sm-r2/vis44-t2 tests/test_vis44_synonym_merge.py tests/test_vis37_id_merge.py tests/test_vis37_locations.py tests/test_vision_drawing_model.py tests/test_vis37_sbml_repeated_rows.py tests/test_vision_generate.py tests/test_vision_web.py tests/test_vision_diagram.py tests/test_vision_labels.py tests/test_vision_layout.py tests/test_vision_side.py tests/test_clean_model_sbml.py tests/test_vis30_sbml_export.py tests/test_vision_checks.py tests/test_clean_model_kgml.py tests/test_web_app.py tests/test_web_postrun.py tests/test_web_diagram_viewer.py tests/test_web_review_reasons.py tests/test_web_svg_result.py tests/test_web_browser_fixes.py tests/test_web_design_system.py tests/test_web_jobs.py tests/test_sbml_vis17_id_guards.py tests/test_sbml_render_pathwhiz_like.py
echo "=== key lines ==="
for f in p1 t2; do echo "--- vis44-$f"; grep -E "HEAD|dirty|files byte|tally|worse|passed|failed|BW_EXIT|EXIT_|survivor" $L/vis44-$f.log | tail -25; done
echo "HEAD_AFTER $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
