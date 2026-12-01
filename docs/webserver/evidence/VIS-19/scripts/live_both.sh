#!/bin/bash
# VIS-19: both live legs, one queued heavy job each (6 GB floor, bound 7200 s > the 5400 s batch timeout)
Q=C:/t/vis-runs/queue.sh; G="C:/Program Files/Git/bin/bash.exe"
"$G" $Q vis19 vis19-live-moco 7200 C:/t/vis19-work/json/live_moco.json 6 C:/t/vis19-work/logs/live_moco.log -- "$G" C:/t/vis19-work/live/live19.sh moco
"$G" $Q vis19 vis19-live-serine 7200 C:/t/vis19-work/json/live_serine.json 6 C:/t/vis19-work/logs/live_serine.log -- "$G" C:/t/vis19-work/live/live19.sh serine
echo LIVE_BOTH_DONE
