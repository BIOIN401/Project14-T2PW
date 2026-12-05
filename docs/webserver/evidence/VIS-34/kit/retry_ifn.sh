#!/bin/bash
# VIS-34 ifn_lambda retry (manager 2026-12-05): batch_run --timeout 7200 (track budget from now on), outer queue/wrapper 9000 s, MINGB 4.
# (inner per-paper cap), --deadline 2.5 h, outer queue/wrapper bound 9000 s (> inner cap + finalization reserve).
G="C:/Program Files/Git/bin/bash.exe"
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
T=C:/t/vis34; O=C:/t/vis-runs/new1203-out; c=ifn_lambda-r2; f=C:/t/vis-runs/v34kit/topics/ifn_lambda.txt
[ -f "$T/.env" ] || { echo "no .env in $T"; exit 2; }
echo "$(date '+%F %T') TREE=$T HEAD=$(git -C "$T" rev-parse --short HEAD) dirty=$(git -C "$T" status --porcelain | wc -l)"
echo "$(date '+%F %T') START $c"
"$G" C:/t/vis-runs/queue.sh new1203 new-$c 9000 "$O/json/$c.json" 4 "$O/logs/$c.log" -- \
  "$G" -c "cd $T && PYTHONPATH=$T/src PYTHONIOENCODING=utf-8 $PY -u -X utf8 scripts/batch_run.py --topics $f --modes strict --out $O/legs/$c --fresh --timeout 7200 --deadline 2.5; echo LIVE_EXIT=\$?"
git -C "$T" checkout -- data/enrichment_cache.json data/id_mapping_cache.json
echo "$(date '+%F %T') END $c $(grep -oE 'LIVE_EXIT=[0-9]+|BW_EXIT=[0-9]+' "$O/logs/$c.log" | tr '\n' ' ') $(grep -E 'RESULT:' -r "$O/legs/$c" 2>/dev/null | tail -1 | cut -c1-200)"
