#!/bin/bash
# batch.sh <tree>: all names of rows.txt on one commit. Limit $1.50: 5 names first, stop if the rest would go over; CAP holds the same limit row by row.
N=C:/t/plant50/night; I=C:/t/plant50/ideas; R=$N/rows.txt; [ -s "$R" ] || exit 1
sum() { cat "$@" 2>/dev/null | grep -h -oE "cost in credits [0-9.e-]+" | awk '{s+=$4} END{printf "%.5f", s+0}'; }
export CAP=$(awk "BEGIN{print $(sum C:/t/plant50/t295/*/*.log C:/t/slimfetch/j311/*.log $I/{old1,old2,new1,new2}/*.log)+0.042+1.50+0.15}")
grep -v '^\s*$' $R > $N/all.txt; head -5 $N/all.txt > $N/first.txt; tail -n +6 $N/all.txt > $N/rest.txt
bash $I/arm.sh night "$1" $N/first.txt 4
c=$(sum $I/night/*.log); n=$(ls $I/night/*.log | wc -l); t=$(wc -l < $N/all.txt)
echo "FIRST FIVE: $n logs, cost $c, all $t would cost $(awk "BEGIN{print $c/$n*$t}"), cap for the round $CAP"
awk "BEGIN{exit !($n<5 || $c/$n*$t>1.50)}" && { echo "STOPPED after five"; exit 1; }
bash $I/arm.sh night "$1" $N/rest.txt 4
echo "BATCH DONE cost $(sum $I/night/*.log)"
