#!/bin/bash
G=C:/t/oq/OQ-50; RED=C:/t/oq/OQ-50-red
RT=C:/t/vis-runs/scratch/oq/OQ-50/rt.sh
B="C:/Program Files/Git/bin/bash.exe"
red() {  # red LABEL PARENT test-file...
  lab=$1; par=$2; shift 2
  git -C $RED checkout -q --detach $par
  for t in "$@"; do git -C $G show HEAD:$t > $RED/$t; done
  echo "=== RED $lab on $par"
  "$B" $RT $RED $lab "$@"
  for t in "$@"; do if git -C $RED ls-files --error-unmatch $t >/dev/null 2>&1; then git -C $RED checkout -q -- $t; else rm -f $RED/$t; fi; done
}
red OQ-50-red7a f542b76d tests/test_oq_50_r7_b1_link_places.py
red OQ-50-red7b bfee22ec tests/test_oq_50_r7_b2_complex_transporter.py
red OQ-50-red7c 15d13f40 tests/test_oq_50_r7_b3_transporter_cell.py
red OQ-50-red7d 6630f472 tests/test_oq_50_r7_b3_boundary_label.py
red OQ-50-red7e 5b83638a tests/test_oq_50_r6_known_place.py
red OQ-50-red7f 09d07ff3 tests/test_oq_50_r7_place_checks.py
cd $G
L=$( (grep -v equivalence_default C:/t/vis-runs/scratch/oq/OQ-50/touch_tests2.txt; ls tests/test_oq_50_*.py) | sort -u | tr '\n' ' ')
"$B" $RT $G OQ-50-g12 $L
echo ROUND7_DONE
