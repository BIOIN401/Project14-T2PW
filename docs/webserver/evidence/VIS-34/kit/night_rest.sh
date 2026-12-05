#!/bin/bash
# COPY of new1203/night.sh restricted to SLUGS="a b c" (VIS-34 restart after the 18:46 reboot). New-pathway live legs, one at a time via queue.sh (heavy lock, RAM floor 4 GB per PO).
# Usage: TREE=C:/t/<worktree> [OUT=C:/t/vis-runs/new1203-out] "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/new1203/night.sh
# Stop between legs: touch $OUT/PAUSE (waits) or $OUT/STOP (ends).
G="C:/Program Files/Git/bin/bash.exe"
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
TOP=C:/t/vis-runs/new1203
T=${TREE:?set TREE to the worktree}; O=${OUT:-C:/t/vis-runs/new1203-out}
[ -f "$T/.env" ] || { echo "no .env in $T (run setup.sh first)"; exit 2; }
mkdir -p "$O/json" "$O/logs" "$O/legs"
echo "$(date '+%F %T') TREE=$T HEAD=$(git -C "$T" rev-parse --short HEAD) dirty=$(git -C "$T" status --porcelain | wc -l)"
for c0 in ${SLUGS:?set SLUGS}; do f=$TOP/$c0.txt
  c=$(basename "$f" .txt)
  [ -f "$O/STOP" ] && { echo "$(date '+%F %T') STOP file, ending"; break; }
  while [ -f "$O/PAUSE" ]; do sleep 60; done
  echo "$(date '+%F %T') START $c"
  "$G" C:/t/vis-runs/queue.sh new1203 new-$c 7200 "$O/json/$c.json" 4 "$O/logs/$c.log" -- \
    "$G" -c "cd $T && PYTHONPATH=$T/src PYTHONIOENCODING=utf-8 $PY -u -X utf8 scripts/batch_run.py --topics $f --modes strict --out $O/legs/$c --fresh --timeout 5400 --deadline 1.7; echo LIVE_EXIT=\$?"
  git -C "$T" checkout -- data/enrichment_cache.json data/id_mapping_cache.json
  echo "$(date '+%F %T') END $c $(grep -oE 'LIVE_EXIT=[0-9]+|BW_EXIT=[0-9]+' "$O/logs/$c.log" | tr '\n' ' ') $(grep -E 'RESULT:' -r "$O/legs/$c" 2>/dev/null | tail -1 | cut -c1-200)"
done
echo "$(date '+%F %T') NEW1203 DONE"
