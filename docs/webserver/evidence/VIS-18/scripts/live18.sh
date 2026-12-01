#!/bin/bash
# VIS-18 live leg on the head tree (git archive of the code commit). usage: live18.sh NAME
# Provider config is loaded by C:/t/corr-assess/scripts/live_launch.py (never printed). Batch timeout 5400 s; the queue
# wrapper bound (7200 s) exceeds it.
NAME=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
TREE=C:/t/vis18-work/head
OUT=C:/t/vis18-work/live/legs/$NAME
mkdir -p C:/t/vis18-work/live/legs
cd $TREE
echo "TREE $TREE  NAME $NAME  start $(date +%T)"
PYTHONPATH=$TREE/src PYTHONIOENCODING=utf-8 $PY -u -X utf8 C:/t/corr-assess/scripts/live_launch.py --script $TREE/scripts/batch_run.py \
  --topics C:/t/vis18-work/live/topics/$NAME.txt --modes strict --out $OUT --fresh --timeout 5400 --deadline 1.7
echo "LIVE_EXIT=$? end $(date +%T)"
