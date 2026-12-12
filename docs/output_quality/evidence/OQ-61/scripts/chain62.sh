#!/bin/bash
B="C:/Program Files/Git/bin/bash.exe"
T=C:/t/oq/OQ-61
export OQ_REF_TREE=C:/t/vis-runs/scratch/oq/OQ-61/emptyref
echo "HEAD $(git -C $T rev-parse HEAD) status: $(git -C $T status --porcelain | tr '\n' ' ')"
echo "== oq kit base"; "$B" C:/t/vis-runs/oqkit/oq.sh C:/t/oq/OQ-61-base oq61-kbase2 2>&1 | tail -14 | cut -c1-300
echo "== oq kit head"; "$B" C:/t/vis-runs/oqkit/oq.sh $T oq61-khead2 2>&1 | tail -14 | cut -c1-300
echo "== compare"; "$B" C:/t/vis-runs/oqkit/oq_compare.sh oq61-kbase2 oq61-khead2 2>&1 | tail -40 | cut -c1-300
echo CHAIN_DONE
