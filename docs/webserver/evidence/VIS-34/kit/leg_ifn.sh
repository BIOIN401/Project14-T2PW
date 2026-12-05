#!/bin/bash
# VIS-34 replacement human signalling leg (manager-approved; JAK-STAT review stopped at ambiguous_review_scope): ifn_lambda PMC13399965. Same settings as night.sh.
G="C:/Program Files/Git/bin/bash.exe"
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
T=C:/t/vis34; O=C:/t/vis-runs/new1203-out; c=ifn_lambda; f=C:/t/vis-runs/v34kit/topics/ifn_lambda.txt
[ -f "$T/.env" ] || { echo "no .env in $T"; exit 2; }
echo "$(date '+%F %T') TREE=$T HEAD=$(git -C "$T" rev-parse --short HEAD) dirty=$(git -C "$T" status --porcelain | wc -l)"
echo "$(date '+%F %T') START $c"
"$G" C:/t/vis-runs/queue.sh new1203 new-$c 7200 "$O/json/$c.json" 4 "$O/logs/$c.log" -- \
  "$G" -c "cd $T && PYTHONPATH=$T/src PYTHONIOENCODING=utf-8 $PY -u -X utf8 scripts/batch_run.py --topics $f --modes strict --out $O/legs/$c --fresh --timeout 5400 --deadline 1.7; echo LIVE_EXIT=\$?"
git -C "$T" checkout -- data/enrichment_cache.json data/id_mapping_cache.json
echo "$(date '+%F %T') END $c $(grep -oE 'LIVE_EXIT=[0-9]+|BW_EXIT=[0-9]+' "$O/logs/$c.log" | tr '\n' ' ') $(grep -E 'RESULT:' -r "$O/legs/$c" 2>/dev/null | tail -1 | cut -c1-200)"
