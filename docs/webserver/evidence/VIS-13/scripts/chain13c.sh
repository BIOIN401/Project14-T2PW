#!/bin/bash
# VIS-13 review round 1: head replays (A/B against the round-0 base), focused, suite2. usage: chain13c.sh TAG
G="C:/Program Files/Git/bin/bash.exe"; W=C:/t/vis13-work; TAG=$1
echo "== ab13 head3"; "$G" $W/scripts/ab13.sh head3 skipbase
echo "== focused13"; "$G" $W/scripts/focused13.sh $TAG
echo "== suite2"; "$G" C:/t/vis-runs/suite2.sh C:/t/vis13 vis13-$TAG
echo "CHAIN13C_DONE"
