#!/usr/bin/env bash
D=C:/t/w12-data
export PYTHONPATH="C:/t/ws-w12/src;C:/t/t2pw-server/deploy/local" PYTHONUTF8=1
export T2PW_DB="$D/jobs.sqlite" T2PW_WORK_ROOT="$D/work" T2PW_BASE_URL=http://127.0.0.1:8832
export T2PW_RATE_KEY_SECRET="$(cat $D/rk)"
export T2PW_PATHBANK_INDEX="$D/idx.sqlite" T2PW_PATHBANK_FILES=C:/t/t2pw-server-data/pathbank-mirror
export T2PW_STRUCTURE_CACHE=C:/t/t2pw-server-data/structcache T2PW_STRUCTURE_BUDGET_S=0
exec C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe -m uvicorn --factory t2pw_deploy:create_app --host 127.0.0.1 --port 8832
