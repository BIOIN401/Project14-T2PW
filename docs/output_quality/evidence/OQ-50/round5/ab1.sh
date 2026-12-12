#!/bin/bash
S=C:/t/vis-runs/scratch/oq/OQ-50
for st in bands cell spine; do
  for side in int head; do
    if [ $side = int ]; then T=C:/t/oq/int; else T=C:/t/oq/OQ-50; fi
    bash $S/z11.sh $T oq50-int5 $st $S/z11/ab-$st-$side irinotecan irinotecan_live urea_cycle 2>&1 | grep -E "crossings"
    bash $S/z11.sh $T oq50-int9 $st $S/z11/ab-$st-$side lipid-a 2>&1 | grep -E "crossings"
  done
done
echo AB1_DONE
