#!/bin/bash
# the kit reads git HEAD and status of its tree: make each scratch tree a throwaway repo with one commit
for t in old new; do
  d=C:/t/vis-runs/scratch/oq/OQ-00c-r5/tree-$t
  git -C $d init -q
  git -C $d add -A
  git -C $d -c user.name=scratch -c user.email=scratch@example.invalid commit -q -m "scratch tree $t: integration src + output_checks of round $t"
  git -C $d rev-parse HEAD
  git -C $d status --porcelain
done
