#!/bin/bash
# VIS-13 chain, one heavy-lock hold: A/B replays, PathWhiz A/B, focused tests, suite2. usage: chain13.sh TAG
G="C:/Program Files/Git/bin/bash.exe"; W=C:/t/vis13-work; TAG=$1
echo "== ab13"; "$G" $W/scripts/ab13.sh head $2
echo "== pw13"; "$G" $W/scripts/pw13.sh head
echo "== focused13"; "$G" $W/scripts/focused13.sh $TAG
echo "== suite2"; "$G" C:/t/vis-runs/suite2.sh C:/t/vis13 vis13-$TAG
echo "CHAIN13_DONE"
