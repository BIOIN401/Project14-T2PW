#!/bin/bash
# VIS-18 live A/B replay of the SAME live stage outputs on base and head: mapping (map_compound_row of every compound
# name, read-only DB via live_launch) and PWML / SBML export (show_replay17.py on the live final_mapped.json).
# usage: live_ab.sh SPEC.json
SPEC=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W=C:/t/vis18-work; L=$W/live; LL=C:/t/corr-assess/scripts/live_launch.py
mkdir -p $L/ab
for lab in base head; do
  src=$W/$lab/src
  for fm in $($PY -I -c "import json,sys;[print(s['slug']+'='+s['run_dir']) for s in json.load(open(sys.argv[1]))]" $SPEC); do
    slug=${fm%%=*}; dir=${fm#*=}
    PYTHONIOENCODING=utf-8 $PY -u -X utf8 $LL --script $L/map_replay.py $src $dir/final_mapped.json $L/ab/map_${slug}_$lab.json > $L/ab/map_${slug}_$lab.txt 2>&1
    echo "EXIT_map_${slug}_$lab=$?"
  done
  PYTHONPATH=$src T2PW_OFFLINE_CURATOR=1 $PY -B -X utf8 $W/ab/scripts/show_replay17.py --src $src --spec $SPEC --out $L/ab/show/$lab > $L/ab/show_$lab.txt 2>&1
  echo "EXIT_show_$lab=$?"
done
echo LIVE_AB_DONE
