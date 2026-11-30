#!/bin/bash
B="C:/Program Files/Git/bin/bash.exe"
W=C:/t/vis-pw12-work
q() { n=$1; to=$2; shift 2; "$B" C:/t/vis-runs/queue.sh vis12 $n $to $W/$n.json 4 $W/$n.log -- "$B" "$@"; }
q foc12 2400 $W/focused12.sh f1
q pw12b 3600 C:/t/vis-pw8-work/scripts/pwab8.sh v12base pb12
q pw12a 3600 C:/t/vis-pw8-work/scripts/pwab8.sh v12a pa12
echo CHAIN_DONE
