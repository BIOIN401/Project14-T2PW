#!/bin/bash
# v34.sh <tree> <slug> <legdir-or-inputdir>      (call with "C:/Program Files/Git/bin/bash.exe")
#   Per pathway: find inputs (leg layout or show dir), draw 4 styles + metrics, hi-res PNGs, served SBML + checks.
#   Output root: $V34OUT (default C:/t/vis-runs/out/vis34): <root>/<slug>/{auto,bands,cell,spine}.svg metrics.json inputs.json served.sbml
#   sbml_report.json summary.txt HEAD.txt ; PNGs in <root>/png/<slug>_<style>.png.  The heavy part runs through queue.sh (holder sm-v34).
#   STEP1=1 : input discovery (+ pwml_ir.json creation if the run dir has none) only, no queue, no drawing.
#   DRYRUN=1: print the queued command only.
TREE=${1:?tree}; SLUG=${2:?slug}; IN=${3:?legdir-or-inputdir}
BASH="C:/Program Files/Git/bin/bash.exe"
export V34OUT=${V34OUT:-C:/t/vis-runs/out/vis34}
OUT=$V34OUT/$SLUG
LOGD=C:/t/vis-runs/logs/sm-v34; mkdir -p "$LOGD" "$OUT/png" "$V34OUT/png"
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
if [ -n "$STEP1" ]; then
  T2PW_OFFLINE_CURATOR=1 PYTHONPATH=$TREE/src $PY -I C:/t/vis-runs/v34kit/find_inputs.py "$TREE" "$SLUG" "$IN" "$OUT" && cat "$OUT/inputs.json"
  exit $?
fi
{ echo "tree: $TREE"; git -C "$TREE" rev-parse HEAD; echo "--- git status --porcelain"; git -C "$TREE" status --porcelain; } > "$OUT/HEAD.txt"
CMD=("$BASH" C:/t/vis-runs/queue.sh sm-v34 v34-$SLUG 1800 $LOGD/v34-$SLUG.json 2 $LOGD/v34-$SLUG.log -- "$BASH" C:/t/vis-runs/v34kit/v34_inner.sh "$TREE" "$SLUG" "$IN")
if [ -n "$DRYRUN" ]; then echo "${CMD[@]}"; exit 0; fi
"${CMD[@]}"
git -C "$TREE" checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "== log tail"; tail -n 12 $LOGD/v34-$SLUG.log
cat "$OUT/summary.txt" 2>/dev/null || { echo "NO summary.txt: failed, see $LOGD/v34-$SLUG.log"; exit 1; }
