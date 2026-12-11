#!/bin/bash
# usage: run_suite.sh RUNID TREE
R=$1; T=$2
mkdir -p C:/t/vis-runs/logs/oq
exec "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh $R $R 3300 \
  C:/t/vis-runs/logs/oq/$R.json 4 C:/t/vis-runs/logs/oq/$R.log -- \
  "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/suite2.sh $T $R
