#!/bin/bash
S=C:/t/vis-runs/scratch/oq/OQ-60
B="C:/Program Files/Git/bin/bash.exe"
"$B" $S/focused3.sh OQ-60-f4 > $S/f4.out 2>&1
echo "STEP focused done rc=$?"
"$B" $S/suite60.sh OQ-60-s3 > $S/s3.out 2>&1
echo "STEP suite done rc=$?"
OQ_REF_TREE=$S/noref "$B" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/OQ-60 oq60-khead2 > $S/k5-head.out 2>&1
echo "STEP kit-head2 done rc=$?"
echo CHAIN_DONE
