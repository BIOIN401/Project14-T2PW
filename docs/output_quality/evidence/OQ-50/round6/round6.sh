#!/bin/bash
G=C:/t/oq/OQ-50; RED=C:/t/oq/OQ-50-red
RT=C:/t/vis-runs/scratch/oq/OQ-50/rt.sh
B="C:/Program Files/Git/bin/bash.exe"
git -C $RED checkout -q --detach 46a0303b
git -C $G show HEAD:tests/test_oq_50_r6_known_place.py > $RED/tests/test_oq_50_r6_known_place.py
echo "=== RED r6 on 46a0303b"
"$B" $RT $RED OQ-50-red6 tests/test_oq_50_r6_known_place.py
rm -f $RED/tests/test_oq_50_r6_known_place.py
cd $G
L=$( (grep -v equivalence_default C:/t/vis-runs/scratch/oq/OQ-50/touch_tests2.txt; ls tests/test_oq_50_*.py) | sort -u | tr '\n' ' ')
"$B" $RT $G OQ-50-g11 $L
echo ROUND6_DONE
