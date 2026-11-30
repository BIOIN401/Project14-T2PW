#!/bin/bash
B="C:/Program Files/Git/bin/bash.exe"
W=C:/t/vis-pw11-work
q() { n=$1; to=$2; shift 2; "$B" C:/t/vis-runs/queue.sh vis11 $n $to $W/$n.json 4 $W/$n.log -- "$B" "$@"; }
q corp11 4800 $W/corp11.sh
q foc11 2400 $W/focused11.sh f1
q pw11b 3600 C:/t/vis-pw8-work/scripts/pwab8.sh v11base pb11
q pw11a 3600 C:/t/vis-pw8-work/scripts/pwab8.sh v11a pa11
echo CHAIN_DONE
