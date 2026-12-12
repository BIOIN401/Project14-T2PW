#!/bin/bash
# usage: runforced.sh RUNID TREE : suite_forced.sh (equivalence + golden seams, stage forced ON in the code of a scratch copy) in ONE queued hold, MINGB 4
RUNID=$1; TREE=$2
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh $RUNID $RUNID 3300 C:/t/vis-runs/logs/oq/$RUNID.json 4 C:/t/vis-runs/logs/oq/$RUNID.log -- "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/scratch/oq/OQ-41/suite_forced.sh $TREE $RUNID
echo "RUNFORCED_EXIT=$?"
