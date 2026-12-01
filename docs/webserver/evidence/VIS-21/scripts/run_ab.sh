#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=C:/t/vis21/src T2PW_OFFLINE_CURATOR=1
$PY -B -X utf8 C:/t/vis21/docs/webserver/evidence/VIS-21/scripts/ab21.py --src C:/t/vis21/src --base C:/t/vis21-work/base --out C:/t/vis21/docs/webserver/evidence/VIS-21/ab21.json
echo "EXIT_ab=$?"
