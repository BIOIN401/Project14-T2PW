#!/bin/bash
# arm.sh <arm> <tree> <rows file> [P]: one arm, P rows at once. PAR_TOTAL = rows running over all arms, so the request rate per host stays the default.
A=$1; WT=$2; R=$3; P=${4:-4}; C=C:/t/plant50/cideas/$A
mkdir -p C:/t/plant50/ideas/$A/runs $C/llm
for d in http pdf throttle; do [ -e $C/$d ] || cmd //c "mklink /J ${C//\//\\}\\$d C:\\Users\\Angad\\Desktop\\SummerBIOIN\\Project14-T2PW\\slim\\.cache\\$d" > /dev/null; done
export SLIM_HTTP_INTERVAL=$(awk "BEGIN{print 0.34*${PAR_TOTAL:-$P}}")
echo "$(date +%H:%M) $A code $(git -C $WT rev-parse --short HEAD) interval $SLIM_HTTP_INTERVAL"
grep -v '^\s*$' "$R" | xargs -d '\n' -n 1 -P "$P" bash C:/t/plant50/ideas/row.sh "$A" "$WT"
echo "$(date +%H:%M) $A ALL_DONE $?"
