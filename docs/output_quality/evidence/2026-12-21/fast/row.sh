#!/bin/bash
# One batch row "n|pmid|name|organism", run from a frozen worktree WT into W. Called by par.sh through xargs.
W=$1; WT=$2; line=$3
IFS='|' read -r n pm name org <<< "$line"
[ -z "$n" ] && exit 0
# a run the model refused (key or credit) is not finished: it runs again, and it stops the batch (xargs ends on 255)
refused() { grep -qs '"status": "incomplete"' "$W/runs/$n/summary.json"; }
[ -f "$W/$n.json" ] && ! refused && { echo "skip $n (already run)"; exit 0; }
u=$(bash C:/t/vis-runs/test-build/usage.sh < /dev/null 2>/dev/null | grep -oE '[0-9]+% used' | head -1 | grep -oE '[0-9]+')
if [ -n "$u" ] && [ "$u" -ge 70 ]; then echo "STOPPED before $n: weekly usage $u%"; exit 255; fi
M=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
echo "$(date +%H:%M) start $n $name (usage ${u:-unknown}%)"
pm_arg=(); [ -n "$pm" ] && pm_arg=(--pmid "$pm")
PYTHONPATH="$WT/slim" PYTHONUTF8=1 SLIM_CACHE_DIR="$M/slim/.cache" "$M/slim/.venv/Scripts/python.exe" \
  "$M/docs/pwml_recovery_sprint/evidence/bounded_run.py" --label "par-$(basename $W)-$n" --timeout 5400 --cwd "$WT/slim" \
  --json "$W/$n.json" -- "$M/slim/.venv/Scripts/python.exe" -m t2pw_slim --env-file "$M/slim/.env" run \
  --name "$name" --organism "$org" "${pm_arg[@]}" --out "$W/runs/$n" > "$W/$n.log" 2>&1 < /dev/null
rc=$?
echo "$(date +%H:%M) done $n exit $rc | $(grep -m1 -E '^(ok|failed|status|abstract_only|incomplete)' "$W/$n.log" | cut -c1-120)"
if refused; then echo "STOPPED after $n: the model refused the key or the credit, no new row starts"; exit 255; fi
