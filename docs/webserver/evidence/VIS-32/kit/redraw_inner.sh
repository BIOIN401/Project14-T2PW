#!/bin/bash
# inner step of redraw.sh (runs inside the queue wrapper): draw + hi-res PNGs. usage: redraw_inner.sh <tree> <label> <inputs-label>
set -e
TREE=$1; LABEL=$2; INL=$3
OUT=C:/t/vis-runs/out/draw/$LABEL
export PYTHONPATH=$TREE/src T2PW_OFFLINE_CURATOR=1
C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe C:/t/vis-runs/kit/drawkit.py "$TREE" "$LABEL" "$INL"
C:/t/e2e3-venv/Scripts/python.exe C:/t/vis-runs/kit/shoot.py "$OUT"
