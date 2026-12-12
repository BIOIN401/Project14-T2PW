#!/bin/bash
# OQ-60 round 4 chain on the committed clean tree e1e22cbb: focused f6, old-code check o1, suite s5, kit base3/head4, redraw base3/head3, compare.
S=C:/t/vis-runs/scratch/oq/OQ-60
B="C:/Program Files/Git/bin/bash.exe"
"$B" $S/f6.sh > $S/f6.out 2>&1
echo "STEP f6 done $(tail -1 $S/f6.out)"
"$B" $S/o1.sh > $S/o1.out 2>&1
echo "STEP o1 done $(tail -1 $S/o1.out)"
"$B" $S/suite60.sh OQ-60-s5 > $S/s5.out 2>&1
echo "STEP suite done rc=$?"
export OQ_REF_TREE=$S/noref
"$B" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/int oq60-kbase3 > $S/k7-base.out 2>&1
echo "STEP kit-base3 done rc=$?"
"$B" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/OQ-60 oq60-khead4 > $S/k7-head.out 2>&1
echo "STEP kit-head4 done rc=$?"
unset OQ_REF_TREE
"$B" C:/t/vis-runs/kit/redraw.sh C:/t/oq/int oq60-rbase3 > $S/r7-base.out 2>&1
echo "STEP redraw-base3 done rc=$?"
"$B" C:/t/vis-runs/kit/redraw.sh C:/t/oq/OQ-60 oq60-rhead3 > $S/r7-head.out 2>&1
echo "STEP redraw-head3 done rc=$?"
"$B" C:/t/vis-runs/kit/compare.sh oq60-rbase3 oq60-rhead3 > $S/c7.out 2>&1
echo "STEP compare done rc=$?"
echo CHAIN_DONE
