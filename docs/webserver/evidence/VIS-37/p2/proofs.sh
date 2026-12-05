#!/bin/bash
# VIS-37 phase 2 proofs on the committed HEAD of C:/t/vr2-37 (run through queue.sh).
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
D=C:/t/vis-runs/scratch/sm-r2/vis37/p2
export T2PW_OFFLINE_CURATOR=1
export PYTHONIOENCODING=utf-8
cd C:/t/vr2-37
git rev-parse HEAD
git status --porcelain
PYTHONPATH=C:/t/vr2-37/src $PY -I C:/t/vis-runs/scratch/sm-r2/regen9.py C:/t/vr2-37/src $D/after9 2>&1 | tail -5
echo "REGEN_EXIT=${PIPESTATUS[0]}"
$PY -I $D/compare_p2.py C:/t/vis-runs/scratch/sm-r2/vis37/p1b/after9 $D/after9 $D/identity_p2.md
PYTHONPATH=C:/t/vr2-37/src $PY -I $D/p2_proof.py C:/t/vr2-37/src $D/final 2>&1 | tail -16
echo "PROOF_EXIT=${PIPESTATUS[0]}"
mkdir -p $D/png
for s in biotin irinotecan menaquinone; do
  C:/t/fmt-venv/Scripts/python.exe -I $D/snw_render.py $D/final/$s.sbml $D/png/${s}_sbmlnetwork.png 2>&1 | tail -3
done
echo "SNW_DONE"
