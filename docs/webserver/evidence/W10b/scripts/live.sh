#!/bin/bash
# W10b live check: Edge screenshots of searches against the mirror exported from the PathBank DB.
W=C:/t/ws-search2-work; S=$W/shots; PORT=8822; BASE=http://127.0.0.1:$PORT
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
EDGE="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
rm -rf $W/edgeprof; mkdir -p $S $W/logs
$PY -I $W/live_app.py > $W/logs/live_server.log 2>&1 &
SPID=$(cat /proc/$!/winpid)
echo "server winpid $SPID"
for i in $(seq 1 60); do curl -s -o /dev/null $BASE/ && break; sleep 1; done
# warm the renders (PubChem structure budget) before Edge, with timing
for pw in PW000779 PW000146 PW002048 PW000005 PW000162 PW000055; do
  curl -s -o /dev/null -m 120 -w "diagram $pw %{http_code} %{size_download}B %{time_total}s\n" $BASE/pathbank/$pw/diagram
  curl -s -o /dev/null -m 60 -w "pwml    $pw %{http_code} %{size_download}B\n" $BASE/pathbank/$pw/pwml
done
shot() { timeout 120 "$EDGE" --headless --disable-gpu --user-data-dir=$W/edgeprof --hide-scrollbars --window-size=1280,1900 --virtual-time-budget=20000 --screenshot=$S/$1.png "$2" > /dev/null 2>&1; echo "$1 $(stat -c %s $S/$1.png 2>/dev/null) $2"; }
shot 01-tca-cycle "$BASE/search?q=TCA+cycle"
shot 02-krebs-alias "$BASE/search?q=krebs+cycle"
shot 03-glycolysis "$BASE/search?q=glycolysis"
shot 04-enterobactin "$BASE/search?q=enterobactin+biosynthesis+E.+coli"
shot 05-citric-acid-human "$BASE/search?q=citric+acid+cycle"
shot 06-urea-cycle "$BASE/search?q=urea+cycle"
shot 07-pentose-phosphate "$BASE/search?q=pentose+phosphate+pathway"
shot 08-tca-mistakes-junk-filtered "$BASE/search?q=TCA+cycle+with+mistakes"
shot 09-yeast-glycolysis "$BASE/search?q=glycolysis+in+Saccharomyces+cerevisiae"
shot 10-not-exported-yet "$BASE/search?q=heme+biosynthesis"
taskkill //PID $SPID //T //F
sleep 1
echo "survivors: $(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'live_app\.py' }).Count" | tr -d '\r')"
echo "LIVE_DONE"
