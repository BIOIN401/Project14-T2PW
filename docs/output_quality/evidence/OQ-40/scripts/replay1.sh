#!/bin/bash
# OQ-40 replay, stage 1: the stage over the four study runs with the real fetcher (fills C:/t/oq/OQ-40/clean_model_cache). No LLM.
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export T2PW_OFFLINE_CURATOR=1
echo "HEAD $(git -C C:/t/oq/OQ-40 rev-parse HEAD)"
$PY -I -u C:/t/vis-runs/scratch/oq/OQ-40/replay.py $@ 2>&1
echo "EXIT_replay=$?"
echo "OQ40_REPLAY_DONE"
