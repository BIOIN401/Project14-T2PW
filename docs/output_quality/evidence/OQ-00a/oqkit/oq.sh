#!/bin/bash
# oq.sh <tree> <label> [<runs-file>]      the Output Quality check kit (OQ-00a); see README.md
#   <runs-file>: lines "slug<TAB>run_dir" (a run_dir holds final_mapped.json); default C:/t/vis-runs/oqkit/runs-study.tsv (biotin, irinotecan, urea_cycle, artemisinin).
#   Output C:/t/vis-runs/out/oq/<label>/ : <slug>/{final_payload.json, <style>.svg (auto bands cell spine), served.sbml, checks.json, score.json, drawing.json,
#   stages.json, png/<slug>_<style>.png}, summary.md, HEAD.txt. One queued heavy job (MINGB 4); no LLM, no network.
#   DRYRUN=1 prints the queued command line only. Start it with run_in_background and wait for the notification; never put a timeout on the waiting shell.
# logs: C:/t/vis-runs/logs/oq/
TREE=${1:?tree}; LABEL=${2:?label}; RUNS=${3:-C:/t/vis-runs/oqkit/runs-study.tsv}
BASH="C:/Program Files/Git/bin/bash.exe"
Q=C:/t/vis-runs/queue.sh
LOGD=C:/t/vis-runs/logs/oq; mkdir -p "$LOGD"
OUT=C:/t/vis-runs/out/oq/$LABEL
CMD=("$BASH" $Q oq-kit oqkit-$LABEL 3600 $LOGD/oqkit-$LABEL.json 4 $LOGD/oqkit-$LABEL.log -- "$BASH" C:/t/vis-runs/oqkit/oq_inner.sh "$TREE" "$LABEL" "$RUNS")
if [ -n "$DRYRUN" ]; then echo "${CMD[@]}"; exit 0; fi
mkdir -p "$OUT"
{ echo "tree: $TREE"; echo "sha: $(git -C "$TREE" rev-parse HEAD)"; echo "runs: $RUNS"; echo "--- git status --porcelain"; git -C "$TREE" status --porcelain; } > "$OUT/HEAD.txt"
"${CMD[@]}"
echo "== log tail"; tail -n 12 $LOGD/oqkit-$LABEL.log
cat "$OUT/summary.md" 2>/dev/null || { echo "NO summary.md: the kit failed, see $LOGD/oqkit-$LABEL.log"; exit 1; }
