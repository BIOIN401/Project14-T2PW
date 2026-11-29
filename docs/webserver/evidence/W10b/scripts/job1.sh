#!/bin/bash
export PYTHONPATH=C:/t/ws-search2/src
cd C:/t/ws-search2
C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe -I C:/t/ws-search2-work/pw/run_pwml_export.py --env-file C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env --pathwhiz C:/t/pwpr/w10b --out C:/t/ws-search2-work/mirror --pw PW000005 PW002386 PW000162
echo "EXPORT_EXIT=$?"
docker rm -f t2pw-pb-pwml >/dev/null 2>&1
echo "containers left:"; docker ps -a --format '{{.Names}}' | grep t2pw-pb
ls -la C:/t/ws-search2-work/mirror/pwml_markups
