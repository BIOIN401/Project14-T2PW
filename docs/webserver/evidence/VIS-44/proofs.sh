#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
S=C:/t/vis-runs/scratch/sm-r2
D=$S/vis44
export T2PW_OFFLINE_CURATOR=1 PYTHONIOENCODING=utf-8
cd C:/t/vr2-44
echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
PYTHONPATH=$D/base/src $PY -I $S/regen9.py $D/base/src $D/base9 2>&1 | tail -2
PYTHONPATH=C:/t/vr2-44/src $PY -I $S/regen9.py C:/t/vr2-44/src $D/after9 2>&1 | tail -2
$PY -I $S/vis37/p1a-fix/compare9.py $D/base9 $D/after9 $D/identity_54.md 2>&1 | head -30
PYTHONPATH=$D/base/src $PY -I $D/metrics_all.py $D/base/src $D/metrics_base37.json 2>&1 | grep -v "^Resolution DB" | tail -14
PYTHONPATH=C:/t/vr2-44/src $PY -I $D/metrics_all.py C:/t/vr2-44/src $D/metrics_vis44.json 2>&1 | grep -v "^Resolution DB" | tail -14
$PY -I $S/vis37/p1b/compare_metrics.py $D/metrics_base37.json $D/metrics_vis44.json $D/metrics_vs37.md 2>&1 | tail -8
$PY -I $S/vis37/p1b/compare_metrics.py $S/vis37/p1b/metrics_base.json $D/metrics_vis44.json $D/metrics_vs_ir.md 2>&1 | tail -8
echo "HEAD_AFTER $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
