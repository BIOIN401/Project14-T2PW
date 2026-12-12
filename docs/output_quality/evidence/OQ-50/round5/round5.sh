#!/bin/bash
# round5.sh : red proofs on the parents, green touch list + all OQ-50 tests on the head, equivalence file alone
G=C:/t/oq/OQ-50; RED=C:/t/oq/OQ-50-red
RT=C:/t/vis-runs/scratch/oq/OQ-50/rt.sh
B="C:/Program Files/Git/bin/bash.exe"
red() { # label parent testfile
  git -C $RED checkout -q --detach $2
  git -C $G show HEAD:tests/$3 > $RED/tests/$3
  echo "=== RED $1 on $2"
  "$B" $RT $RED OQ-50-red5-$1 tests/$3
  rm -f $RED/tests/$3
}
red b1 30684993 test_oq_50_b1_transporter_place.py
red s2 8717d2bf test_oq_50_s2_pathway_end.py
red s3 afcdba9f test_oq_50_s3_state_record.py
red n3 346a279c test_oq_50_n3_gap_support.py
red s1 90944e1d test_oq_50_s1_transporter_place_check.py
red badge 1869d5ef test_oq_50_badge_slot.py
cd $G
L=$( (grep -v equivalence_default C:/t/vis-runs/scratch/oq/OQ-50/touch_tests2.txt; ls tests/test_oq_50_*.py) | sort -u | tr '\n' ' ')
"$B" $RT $G OQ-50-g9 $L
echo "=== equivalence_default alone"
"$B" $RT $G OQ-50-eq9 tests/test_equivalence_default_path.py
echo ROUND5_DONE
