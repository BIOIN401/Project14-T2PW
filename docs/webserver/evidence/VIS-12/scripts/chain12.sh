#!/bin/bash
B="C:/Program Files/Git/bin/bash.exe"
W=C:/t/vis-pw12-work
q() { n=$1; to=$2; shift 2; "$B" C:/t/vis-runs/queue.sh vis12 $n $to $W/$n.json 4 $W/$n.log -- "$B" "$@"; }
export TREE=C:/t/vis-pw12 REND=1
q corp12 4800 $W/corp12.sh
q head12 3000 $W/quick12.sh v12a
echo CHAIN_DONE
