#!/bin/bash
# inner step of v34.sh (inside the queue wrapper): inputs, draw, PNGs, SBML, summary.txt.  usage: v34_inner.sh <tree> <slug> <input>
TREE=$1; SLUG=$2; IN=$3
V34OUT=${V34OUT:-C:/t/vis-runs/out/vis34}
OUT=$V34OUT/$SLUG; K=C:/t/vis-runs/v34kit
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=$TREE/src T2PW_OFFLINE_CURATOR=1 V34OUT
rm -f "$OUT/summary.txt" "$OUT/summary_draw.txt" "$OUT/summary_sbml.txt"
IRLINE=$($PY -I $K/find_inputs.py "$TREE" "$SLUG" "$IN" "$OUT" | grep '^IR_DIR=') || { echo "find_inputs failed"; exit 1; }
IRDIR=${IRLINE#IR_DIR=}
$PY -I $K/drawkit_v34.py "$TREE" "$SLUG" "$IRDIR" || exit 2
C:/t/e2e3-venv/Scripts/python.exe C:/t/vis-runs/kit/shoot.py "$OUT" || exit 3   # reads <OUT>/shoot_jobs.json
mv "$OUT/shoot_jobs.json" "$OUT/shoot_jobs.done.json" 2>/dev/null
$PY -I $K/sbml_v34.py "$TREE" "$SLUG" "$OUT" || exit 4
{ echo "inputs: $(cat "$OUT/inputs.json" | tr -d '\n ' | cut -c1-400)"; cat "$OUT/summary_draw.txt" "$OUT/summary_sbml.txt"; } > "$OUT/summary.txt"
