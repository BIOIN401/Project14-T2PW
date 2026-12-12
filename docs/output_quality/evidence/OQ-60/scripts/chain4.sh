#!/bin/bash
# OQ-60 chain: oq kit base + head (no reference scoring: the OQ-00a score() cannot read the merged reference), redraw kit base + head, suite on head.
S=C:/t/vis-runs/scratch/oq/OQ-60
B="C:/Program Files/Git/bin/bash.exe"
export OQ_REF_TREE=$S/noref
"$B" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/int oq60-kbase > $S/k4-base.out 2>&1
echo "STEP kit-base done rc=$?"
"$B" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/OQ-60 oq60-khead > $S/k4-head.out 2>&1
echo "STEP kit-head done rc=$?"
unset OQ_REF_TREE
"$B" C:/t/vis-runs/kit/redraw.sh C:/t/oq/int oq60-rbase > $S/r4-base.out 2>&1
echo "STEP redraw-base done rc=$?"
"$B" C:/t/vis-runs/kit/redraw.sh C:/t/oq/OQ-60 oq60-rhead > $S/r4-head.out 2>&1
echo "STEP redraw-head done rc=$?"
"$B" $S/suite60.sh OQ-60-s2 > $S/s2.out 2>&1
echo "STEP suite done rc=$?"
echo CHAIN_DONE
