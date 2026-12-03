#!/bin/bash
# redraw.sh <tree> <label> [<inputs-label>]     (inputs-label default d1203)
#   Draws 9 pathways x 4 styles (auto bands cell spine) from existing pwml_ir.json inputs with <tree>'s code
#   (no pipeline replay) into C:/t/vis-runs/out/draw/<label>/ : <slug>/{style}.svg, <slug>/metrics.json, metrics.json,
#   summary.txt, png/<slug>_<style>.png (native size, device scale 2), HEAD.txt. Runs through the heavy-lock queue (MINGB 2).
#   REPLAY=1 redraw.sh <tree> <label>   first re-runs quick12.sh (writes show/<label>, item6/<label>; MINGB 4, 1h), then draws from them.
#   DRYRUN=1 prints the queued command lines only.
# logs: C:/t/vis-runs/logs/sm-m/
TREE=${1:?tree}; LABEL=${2:?label}; INL=${3:-d1203}
BASH="C:/Program Files/Git/bin/bash.exe"
Q=C:/t/vis-runs/queue.sh
LOGD=C:/t/vis-runs/logs/sm-m; mkdir -p "$LOGD"
OUT=C:/t/vis-runs/out/draw/$LABEL
if [ -n "$REPLAY" ]; then
  INL=$LABEL
  RCMD=("$BASH" $Q sm-m-kit replay-$LABEL 3600 $LOGD/replay-$LABEL.json 4 $LOGD/replay-$LABEL.log -- env TREE="$TREE" REND= "$BASH" C:/t/vis-pw12-work/quick12.sh "$LABEL")
  if [ -n "$DRYRUN" ]; then echo "${RCMD[@]}"; else "${RCMD[@]}" || exit 1; fi
fi
DCMD=("$BASH" $Q sm-m-kit redraw-$LABEL 1800 $LOGD/redraw-$LABEL.json 2 $LOGD/redraw-$LABEL.log -- "$BASH" C:/t/vis-runs/kit/redraw_inner.sh "$TREE" "$LABEL" "$INL")
if [ -n "$DRYRUN" ]; then echo "${DCMD[@]}"; exit 0; fi
mkdir -p "$OUT/png"
{ echo "tree: $TREE"; echo "inputs: $INL"; git -C "$TREE" rev-parse HEAD; echo "--- git status --porcelain"; git -C "$TREE" status --porcelain; } > "$OUT/HEAD.txt"
"${DCMD[@]}"
echo "== log tail"; tail -n 14 $LOGD/redraw-$LABEL.log
cat "$OUT/summary.txt" 2>/dev/null || { echo "NO summary.txt: redraw failed, see $LOGD/redraw-$LABEL.log"; exit 1; }
