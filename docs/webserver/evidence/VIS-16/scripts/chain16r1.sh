#!/bin/bash
# VIS-16 review round 1: head replays (base replays of round 0 reused), focused tests, suite2 -- one heavy-lock hold.
G="C:/Program Files/Git/bin/bash.exe"; W=C:/t/vis16-work; TAG=$1
echo "== ab16 head2"; "$G" $W/s/ab16.sh head2 skipbase
echo "== focused16"; "$G" $W/s/focused16.sh $TAG
echo "== suite2"; "$G" C:/t/vis-runs/suite2.sh C:/t/vis16 vis16-$TAG
echo "CHAIN16R1_DONE"
