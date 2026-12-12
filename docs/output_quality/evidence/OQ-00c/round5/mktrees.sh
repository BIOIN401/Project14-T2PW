#!/bin/bash
# Two scratch trees = integration src (has OQ-20) + reference/, differing ONLY in output_checks.py:
#   tree-old: output_checks.py of ed4dad04 (round 4)   tree-new: output_checks.py of 97ce3125 (round 5)
R=C:/t/vis-runs/scratch/oq/OQ-00c-r5
INT=C:/t/oq/int
W=C:/t/oq/OQ-00c
for t in old new; do
  rm -rf $R/tree-$t
  mkdir -p $R/tree-$t
  git -C $INT archive HEAD src | tar -x -C $R/tree-$t
  git -C $INT archive HEAD reference 2>/dev/null | tar -x -C $R/tree-$t
done
git -C $W show ed4dad04:src/t2pw/vision/checks/output_checks.py > $R/tree-old/src/t2pw/vision/checks/output_checks.py
git -C $W show 97ce3125:src/t2pw/vision/checks/output_checks.py > $R/tree-new/src/t2pw/vision/checks/output_checks.py
git -C $INT rev-parse HEAD
ls $R/tree-old
cmp $R/tree-old/src/t2pw/vision/diagram/render.py $R/tree-new/src/t2pw/vision/diagram/render.py && echo same-render
diff -rq $R/tree-old $R/tree-new
