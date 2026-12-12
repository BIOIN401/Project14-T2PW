#!/bin/bash
# cap14.sh <off|on> <tag>: the kit on C:/t/oq/OQ-50 for all 14, mode off (anchoring 0, consolidation 0) or on (both 1), label oq76-<tag>-<mode>
M=$1; TAG=$2
export OQ_REF_TREE=C:/t/vis-runs/scratch/oq/OQ-50m/emptyref
if [ "$M" = on ]; then export OQ_RHEA_ANCHORING=1 T2PW_CONSOLIDATION=1; else export OQ_RHEA_ANCHORING=0 T2PW_CONSOLIDATION=0; fi
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/oqkit/oq_one.sh C:/t/oq/OQ-50 oq76-$TAG-$M C:/t/vis-runs/scratch/oq/OQ-76/runs14.tsv
