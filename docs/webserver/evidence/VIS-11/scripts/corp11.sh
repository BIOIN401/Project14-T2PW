#!/bin/bash
B="C:/Program Files/Git/bin/bash.exe"
for pair in "c11base C:/t/vis-pw11-base/src" "c11head C:/t/vis-pw11/src"; do
  set -- $pair
  "$B" C:/t/vis-pw8-work/scripts/corpus.sh $1 $2
done
