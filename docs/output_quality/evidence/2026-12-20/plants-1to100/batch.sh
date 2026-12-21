# Plant rows 1-100 by name, Arabidopsis thaliana, unscored. Stops at 37% weekly usage; skips rows already run.
cd C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim || exit 1
W=C:/t/vis-runs/slim-1to100
mkdir -p $W/runs
while IFS='|' read -r n pmid name org; do
  [ -n "$n" ] || continue
  [ -f $W/$n.json ] && { echo "skip $n (already run)"; continue; }
  u=$(bash C:/t/vis-runs/test-build/usage.sh < /dev/null 2>/dev/null | grep -oE '[0-9]+% used' | head -1 | grep -oE '[0-9]+')
  if [ -n "$u" ] && [ "$u" -ge 37 ]; then echo "STOPPED before $n: weekly usage $u%"; exit 3; fi
  echo "$(date +%H:%M) start $n $name (usage ${u:-unknown}%)"
  .venv/Scripts/python.exe ../docs/pwml_recovery_sprint/evidence/bounded_run.py --label plant-$n --timeout 2700 --heavy-lock PLANT1TO100 --json $W/$n.json -- .venv/Scripts/python.exe -m t2pw_slim run --name "$name" --organism "$org" --out $W/runs/$n > $W/$n.log 2>&1 < /dev/null
  echo "$(date +%H:%M) done $n exit $? | $(grep -m1 -E '^(ok|failed|status)' $W/$n.log)"
done < $W/batch.txt
echo ALL_DONE
