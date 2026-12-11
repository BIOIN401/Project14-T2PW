#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
echo "HEAD $(git -C C:/t/oq/OQ-40 rev-parse HEAD)"
$PY -I -X utf8 -u C:/t/vis-runs/scratch/oq/OQ-40/rr/replay2.py "$@" 2>&1
echo "EXIT_replay=$?"
echo "OQ40_REPLAY_DONE"
