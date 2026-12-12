#!/bin/bash
# chain63.sh: round 2 final queued runs on the committed clean tree C:/t/oq/OQ-61, one after the other
B="C:/Program Files/Git/bin/bash.exe"
S=C:/t/vis-runs/scratch/oq/OQ-61
T=C:/t/oq/OQ-61
echo "HEAD $(git -C $T rev-parse HEAD) status: $(git -C $T status --porcelain | tr '\n' ' ')"
cd $T
FILES="tests/test_oq_61_cycle_ring.py tests/test_oq_60_drawing_completeness.py tests/test_oq_00a_output_checks.py tests/test_oq_13_drawing.py tests/test_oq_40_rhea_anchoring.py $(ls tests/test_vision_*.py | tr '\n' ' ') tests/test_sbml_layout.py tests/test_sbml_render_pathwhiz_like.py tests/test_sbml_vis17_id_guards.py tests/test_vis30_sbml_export.py tests/test_vis37_sbml_repeated_rows.py tests/test_clean_model_sbml.py"
echo "== f2"; "$B" $S/focus.sh OQ-61-f2 $T $FILES 2>&1 | tail -3
echo "== s2"; "$B" C:/t/vis-runs/queue.sh OQ-61-s2 OQ-61-s2 3000 C:/t/vis-runs/logs/oq/OQ-61-s2.json 4 C:/t/vis-runs/logs/oq/OQ-61-s2.log -- "$B" C:/t/vis-runs/suite2.sh $T OQ-61-s2 2>&1 | tail -3
echo "== redraw head"; "$B" C:/t/vis-runs/kit/redraw.sh $T oq61-h3 2>&1 | tail -3
echo CHAIN_DONE
