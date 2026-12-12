#!/bin/bash
# bis2.sh STYLE LABEL SLUG commit... : crossings of one pathway at each commit (red worktree), same payload
S=C:/t/vis-runs/scratch/oq/OQ-50
st=$1; lab=$2; slug=$3; shift 3
for c in "$@"; do
  git -C C:/t/oq/OQ-50-red checkout -q --detach $c
  echo "== $c $(git -C C:/t/oq/OQ-50-red log -1 --format=%s $c | cut -c1-70)"
  bash $S/z11.sh C:/t/oq/OQ-50-red $lab $st $S/z11/b2-$st-$c $slug 2>&1 | grep crossings
done
echo BIS_DONE
