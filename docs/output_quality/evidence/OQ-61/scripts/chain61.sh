#!/bin/bash
# chain61.sh: the final queued runs on the committed clean tree C:/t/oq/OQ-61, one after the other
B="C:/Program Files/Git/bin/bash.exe"
S=C:/t/vis-runs/scratch/oq/OQ-61
T=C:/t/oq/OQ-61
echo "HEAD $(git -C $T rev-parse HEAD) status: $(git -C $T status --porcelain | tr '\n' ' ')"
cd $T
FILES="tests/test_oq_61_cycle_ring.py tests/test_oq_60_drawing_completeness.py tests/test_oq_00a_output_checks.py tests/test_oq_13_drawing.py tests/test_oq_40_rhea_anchoring.py $(ls tests/test_vision_*.py | tr '\n' ' ') tests/test_sbml_layout.py tests/test_sbml_render_pathwhiz_like.py tests/test_sbml_vis17_id_guards.py tests/test_vis30_sbml_export.py tests/test_vis37_sbml_repeated_rows.py tests/test_clean_model_sbml.py"
echo "== f1"; "$B" $S/focus.sh OQ-61-f1 $T $FILES 2>&1 | tail -3
echo "== s1"; "$B" C:/t/vis-runs/queue.sh OQ-61-s1 OQ-61-s1 3000 C:/t/vis-runs/logs/oq/OQ-61-s1.json 4 C:/t/vis-runs/logs/oq/OQ-61-s1.log -- "$B" C:/t/vis-runs/suite2.sh $T OQ-61-s1 2>&1 | tail -3
echo "== redraw head"; "$B" C:/t/vis-runs/kit/redraw.sh $T oq61-h2 2>&1 | tail -12
echo "== oq kit base"; "$B" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/OQ-61-base oq61-kbase 2>&1 | tail -4
echo "== oq kit head"; "$B" C:/t/vis-runs/oqkit/oq.sh $T oq61-khead 2>&1 | tail -4
echo "== compare"; "$B" C:/t/vis-runs/oqkit/oq_compare.sh oq61-kbase oq61-khead 2>&1 | tail -20
echo CHAIN_DONE
