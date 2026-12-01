#!/bin/bash
Q=C:/t/vis-runs/queue.sh; G="C:/Program Files/Git/bin/bash.exe"
"$G" $Q vis18 vis18-ab4 3600 C:/t/vis18-work/json/ab4.json 4 C:/t/vis18-work/logs/ab4.log -- "$G" C:/t/vis18-work/ab/scripts/ab18.sh head 0b01c5df skipbase
"$G" $Q vis18 vis18-chain3 5400 C:/t/vis18-work/json/chain3.json 4 C:/t/vis18-work/logs/chain3.log -- "$G" C:/t/vis18-work/scripts/chain18.sh c3
echo R1_JOBS_DONE
