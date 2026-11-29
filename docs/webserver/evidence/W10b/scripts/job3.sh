#!/bin/bash
export PYTHONPATH=C:/t/ws-search2/src
cd C:/t/ws-search2
C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe -I C:/t/ws-search2-work/pw/run_pwml_export.py --env-file C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env --pathwhiz C:/t/pwpr/w10b --out C:/t/ws-search2-work/prof_out --script C:/t/ws-search2/scripts/webserver/pathbank_pwml_profile.rb --pw cache:PW002048
echo "PROFILE_EXIT=$?"
docker rm -f t2pw-pb-pwml >/dev/null 2>&1
