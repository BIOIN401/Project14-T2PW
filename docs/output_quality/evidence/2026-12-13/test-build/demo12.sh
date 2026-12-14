#!/bin/bash
# demo12.sh JOBLIST OUTDIR : like runjobs.sh, but a row may have no PMID (pathway name alone), and the watcher has an overall 14 h bound.
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
cd C:/t/vis-runs/test-build
FIRST=$(( $($PY items.py max) + 1 )); mkdir -p "$2"
while IFS='|' read -r n o p; do
  [ -z "$n" ] && continue
  if [ -n "$p" ]; then
    curl -s -o /dev/null -w "$n %{http_code}\n" -X POST http://127.0.0.1:8811/submit --form-string "name_1=$n" \
      --form-string "organism_1=$o" --form-string "pmids_1=$p" --form-string consent=1
  else
    curl -s -o /dev/null -w "$n %{http_code}\n" -X POST http://127.0.0.1:8811/submit --form-string "name_1=$n" \
      --form-string "organism_1=$o" --form-string consent=1
  fi
done < "$1"
echo "first item $FIRST"
PYTHONUTF8=1 timeout 50400 $PY -u known5.py $FIRST "$2"
echo "WATCHER_EXIT=$?"
echo JOBS_DONE
