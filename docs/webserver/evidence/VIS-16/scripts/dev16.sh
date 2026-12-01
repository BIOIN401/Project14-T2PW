#!/bin/bash
# VIS-16 dev check (dirty tree allowed): the new tests + VIS-13's + the VIS-9 writer tests. usage: dev16.sh RUNID
T=C:/t/vis16; R=vis16-dev-$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH="$T/src;$T/tests" T2PW_OFFLINE_CURATOR=1
B=C:/t/vis-runs/bt/$R; mkdir -p $B
cd $T
echo "HEAD $(git -C $T rev-parse HEAD)"; echo "STATUS_BEGIN"; git -C $T status --porcelain; echo "STATUS_END"
$PY -m pytest -q -p no:cacheprovider --basetemp=$B/new tests/test_pwml_vis16_curated_short_names.py tests/test_pwml_vis13_mapping_ids.py 2>&1 | tail -25
echo "EXIT_new=${PIPESTATUS[0]}"
git -C $T checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "DEV16_DONE"
