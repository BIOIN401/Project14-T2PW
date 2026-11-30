#!/bin/bash
B="C:/Program Files/Git/bin/bash.exe"
W=C:/t/vis-pw11-work
q() { n=$1; to=$2; shift 2; "$B" C:/t/vis-runs/queue.sh vis11 $n $to $W/$n.json 4 $W/$n.log -- "$B" "$@"; }
q foc11b 2400 $W/focused11.sh f2
q suite11 3600 C:/t/vis-runs/suite2.sh C:/t/vis-pw11 vis11
echo FINAL_DONE
