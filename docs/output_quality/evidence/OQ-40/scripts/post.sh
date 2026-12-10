#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
echo "HEAD $(git -C C:/t/oq/OQ-40 rev-parse HEAD)"
echo "--- view_check"; $PY -I -X utf8 -u C:/t/vis-runs/scratch/oq/OQ-40/rr/view_check.py 2>&1
echo "--- render_check"; $PY -I -X utf8 -u C:/t/vis-runs/scratch/oq/OQ-40/rr/render_check2.py 2>&1 | cut -c1-700
echo "EXIT_post=$?"
echo "OQ40_POST_DONE"
