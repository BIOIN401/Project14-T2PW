#!/bin/bash
# VIS-16: A/B replays (base 3506f92e vs head), focused tests, suite2 -- one heavy-lock hold. usage: chain16.sh TAG
G="C:/Program Files/Git/bin/bash.exe"; W=C:/t/vis16-work; TAG=$1
echo "== ab16"; "$G" $W/s/ab16.sh head
echo "== focused16"; "$G" $W/s/focused16.sh $TAG
echo "== suite2"; "$G" C:/t/vis-runs/suite2.sh C:/t/vis16 vis16-$TAG
echo "CHAIN16_DONE"
