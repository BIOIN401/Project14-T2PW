#!/bin/bash
# VIS-19 Glu / ACP probe on base and head (live DB, read-only via live_launch)
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W=C:/t/vis19-work; LL=C:/t/corr-assess/scripts/live_launch.py
mkdir -p $W/probe
PYTHONIOENCODING=utf-8 $PY -u -B -X utf8 $LL --script $W/scripts/probe_glu.py $W/base/src $W/probe/base.json; echo "EXIT_base=$?"
PYTHONIOENCODING=utf-8 $PY -u -B -X utf8 $LL --script $W/scripts/probe_glu.py $W/head/src $W/probe/head.json --paper; echo "EXIT_head=$?"
