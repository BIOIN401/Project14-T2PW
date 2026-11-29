#!/bin/bash
# W10b review re-check: three searches on 8822, one Edge at a time.
W=C:/t/ws-search2-work; S=$W/shots; PORT=8822; BASE=http://127.0.0.1:$PORT
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
EDGE="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
rm -rf $W/edgeprof2; mkdir -p $S
$PY -I $W/live_app.py > $W/logs/live2_server.log 2>&1 &
SPID=$(cat /proc/$!/winpid)
echo "server winpid $SPID"
for i in $(seq 1 60); do curl -s -o /dev/null $BASE/ && break; sleep 1; done
shot() { timeout 120 "$EDGE" --headless --disable-gpu --user-data-dir=$W/edgeprof2 --hide-scrollbars --window-size=1280,1900 --virtual-time-budget=20000 --screenshot=$S/$1.png "$2" > /dev/null 2>&1; echo "$1 $(stat -c %s $S/$1.png 2>/dev/null) $2"; }
shot 11-krebs-cycle-r2 "$BASE/search?q=krebs+cycle"
shot 12-cac-r2 "$BASE/search?q=cac"
shot 13-tca-cycle-r2 "$BASE/search?q=TCA+cycle"
taskkill //PID $SPID //T //F
sleep 1
echo "survivors: $(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'live_app\.py' }).Count" | tr -d '\r')"
echo "LIVE2_DONE"
