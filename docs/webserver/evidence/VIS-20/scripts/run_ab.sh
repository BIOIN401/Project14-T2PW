#!/bin/bash
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
export PYTHONPATH=C:/t/vis20/src T2PW_OFFLINE_CURATOR=1
$PY -B -X utf8 C:/t/vis20/docs/webserver/evidence/VIS-20/scripts/ab20.py --src C:/t/vis20/src --base C:/t/vis20-work/base --out C:/t/vis20/docs/webserver/evidence/VIS-20/ab20.json
echo "EXIT_ab=$?"
