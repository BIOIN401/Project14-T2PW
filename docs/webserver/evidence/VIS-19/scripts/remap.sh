#!/bin/bash
# VIS-19 remap replay, base (ef0c8c65) then head (archive), same DB memo. usage: remap.sh RUNID [ONLY]
R=$1; ONLY=$2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W=C:/t/vis19-work; LL=C:/t/corr-assess/scripts/live_launch.py
mkdir -p $W/remap/$R
for lab in ${LABS:-base head}; do
  extra=""; [ $lab = head ] && extra="--paper"
  PYTHONIOENCODING=utf-8 $PY -u -B -X utf8 $LL --script $W/scripts/remap_replay.py --src $W/$lab/src --label $lab \
    --out $W/remap/$R --memo $W/remap/$R/dbmemo.json $extra ${ONLY:+--only $ONLY} > $W/remap/$R/$lab.txt 2>&1
  echo "EXIT_$lab=$?"; tail -2 $W/remap/$R/$lab.txt
done
echo REMAP_SH_DONE
