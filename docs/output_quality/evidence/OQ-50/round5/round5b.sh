#!/bin/bash
G=C:/t/oq/OQ-50
RT=C:/t/vis-runs/scratch/oq/OQ-50/rt.sh
B="C:/Program Files/Git/bin/bash.exe"
cd $G
L=$( (grep -v equivalence_default C:/t/vis-runs/scratch/oq/OQ-50/touch_tests2.txt; ls tests/test_oq_50_*.py) | sort -u | tr '\n' ' ')
"$B" $RT $G OQ-50-g10 $L
echo ROUND5B_DONE
