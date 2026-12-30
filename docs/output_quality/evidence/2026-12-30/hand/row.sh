#!/bin/bash
# row.sh <arm> <tree> "n|pmid|name|organism": one live run. Arm = idea + repeat (old1 old2 b1 b2 ...), each arm has its own model cache.
A=$1; WT=$2; IFS='|' read -r n pm name org <<< "$3"; org=${org%$'\r'}; [ -z "$n" ] && exit 0
T=C:/t/plant50/ideas; W=$T/$A; M=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
[ -f $W/$n.json ] && { echo "skip $A $n"; exit 0; }
u=$(bash C:/t/vis-runs/test-build/usage.sh < /dev/null 2>/dev/null | grep -oE '[0-9]+% used' | head -1 | grep -oE '[0-9]+')
[ -n "$u" ] && [ "$u" -ge 90 ] && { echo "STOPPED usage $u"; exit 255; }
# every live run of the round: job 286 ($0.042), job 295's test, job 311's smoke, all arms here. $0.05 for this row and each of 3 beside it
s=$(cat C:/t/plant50/t295/*/*.log C:/t/slimfetch/j311/*.log $T/*/*.log 2>/dev/null | grep -h -oE "cost in credits [0-9.e-]+" | awk '{s+=$4} END{print s+0.042}')
awk "BEGIN{exit !($s+0.20>${CAP:-3.00})}" && { echo "STOPPED before $A $n: spent $s"; exit 255; }
PYTHONPATH="$WT/slim" PYTHONUTF8=1 SLIM_CACHE_DIR="C:/t/plant50/cideas/$A" "$M/slim/.venv/Scripts/python.exe" \
  "$M/docs/pwml_recovery_sprint/evidence/bounded_run.py" --label "ideas-$A-$n" --timeout 2400 --cwd "$WT/slim" --json "$W/$n.json" -- \
  "$M/slim/.venv/Scripts/python.exe" -m t2pw_slim --env-file "$M/slim/.env" run --name "$name" --organism "$org" --out "$W/runs/$n" > "$W/$n.log" 2>&1 < /dev/null
echo "$(date +%H:%M) $A $n exit $? spent-before $s | $(grep -h -oE 'cost in credits [0-9.e-]+' $W/$n.log)"
grep -qs '"status": "incomplete"' "$W/runs/$n/summary.json" && { echo "STOPPED: the model refused the key or the credit"; exit 255; }
exit 0
