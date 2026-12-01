#!/bin/bash
# VIS-19 live leg on the head tree (git archive of the code commit), map_payload inputs captured by the sitecustomize
# hook (VIS19_DUMP). usage: live19.sh NAME   (topics in live/topics/NAME.txt; batch timeout 5400 s < queue bound 7200 s)
NAME=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
TREE=C:/t/vis19-work/head
OUT=C:/t/vis19-work/live/legs/$NAME
mkdir -p C:/t/vis19-work/live/legs
cd $TREE
echo "TREE $TREE  NAME $NAME  start $(date +%T)"
VIS19_DUMP=C:/t/vis19-work/live/dump/$NAME PYTHONPATH="C:/t/vis19-work/live/hook;$TREE/src" PYTHONIOENCODING=utf-8 \
  $PY -u -X utf8 C:/t/corr-assess/scripts/live_launch.py --script $TREE/scripts/batch_run.py \
  --topics C:/t/vis19-work/live/topics/$NAME.txt --modes strict --out $OUT --fresh --timeout 5400 --deadline 1.7
echo "LIVE_EXIT=$? end $(date +%T)"
