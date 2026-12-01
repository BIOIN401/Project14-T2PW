#!/bin/bash
# both live legs, one queued heavy job each, one after the other
Q=C:/t/vis-runs/queue.sh; G="C:/Program Files/Git/bin/bash.exe"
"$G" $Q vis18 vis18-live-furo 7200 C:/t/vis18-work/json/live_furo.json 6 C:/t/vis18-work/logs/live_furo.log -- "$G" C:/t/vis18-work/live/live18.sh furochromone
"$G" $Q vis18 vis18-live-coa 7200 C:/t/vis18-work/json/live_coa.json 6 C:/t/vis18-work/logs/live_coa.log -- "$G" C:/t/vis18-work/live/live18.sh coenzyme-a
echo LIVE_BOTH_DONE
