#!/bin/bash
# usage: run_replay.sh TREE LABEL   -> replays the four study runs through that tree's pre-freeze step
T=$1; L=$2
mkdir -p C:/t/vis-runs/logs/oq C:/t/vis-runs/scratch/oq/OQ-15/replay
cd $T
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh oq15-replay-$L oq15-replay-$L 900 \
  C:/t/vis-runs/logs/oq/oq15-replay-$L.json 2 C:/t/vis-runs/logs/oq/oq15-replay-$L.log -- \
  env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe -I \
  C:/t/vis-runs/scratch/oq/OQ-15/replay.py C:/t/vis-runs/scratch/oq/OQ-15/replay/$L $T
