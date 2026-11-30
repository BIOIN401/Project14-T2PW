#!/bin/bash
# usage: TREE=... quick12.sh LABEL  -- replay 8 showcases + item6, content check11 vs base (if LABEL != base), m8 metrics, renders
L=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W8=C:/t/vis-pw8-work
W=C:/t/vis-pw12-work
T=${TREE:-C:/t/vis-pw12}
mkdir -p $W/show $W/item6 $W/cc_show/$L $W/cc_item6/$L $W/metrics $W/renders
echo "HEAD $(git -C $T rev-parse HEAD) dirty=$(git -C $T status --porcelain | tr '\n' ' ')"
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1
$PY -B -X utf8 $W8/scripts/show_replay.py --src $T/src --spec $W8/spec.json --out $W/show/$L > $W/logs_show_$L.txt 2>&1
echo "EXIT_show=$?"
$PY -B -X utf8 $W8/scripts/show_replay.py --src $T/src --spec $W8/spec_item6.json --out $W/item6/$L > $W/logs_item6_$L.txt 2>&1
echo "EXIT_item6=$?"
for s in menaquinone enterobactin lipid-a ceramide-sphingolipid chlorophyll coenzyme-a sour-taste furochromone; do cp $W/show/$L/$s/pathway.pwml $W/cc_show/$L/$s.pwml; done
cp $W/item6/$L/ent-item6/pathway.pwml $W/cc_item6/$L/ent-item6.pwml
git -C $T checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
unset PYTHONPATH
$PY -I -X utf8 $W8/scripts/m8.py $W/metrics/m_$L.json $W/cc_show/$L/*.pwml $W/cc_item6/$L/ent-item6.pwml
echo "EXIT_m8=$?"
if [ "$L" != "v12base" ]; then
 $PY -I -X utf8 $W/content_check11.py $W/cc_show/v12base $W/cc_show/$L $W/metrics/cc_$L.json
 $PY -I -X utf8 $W/content_check11.py $W/cc_item6/v12base $W/cc_item6/$L $W/metrics/cci6_$L.json
 $PY -I -X utf8 $W/content_check11.py $W/cc_show/v12base $W/cc_show/$L $W/metrics/ccs_$L.json strict | head -c 300
fi
export T2PW_STRUCTURE_CACHE=C:/t/vis-pw8-work/structcache T2PW_STRUCTURE_BUDGET_S=${SB:-90}
if [ -n "$REND" ]; then $PY -I -X utf8 C:/t/vis-iter/rend.py $T $W/renders/$L $W/cc_item6/$L/ent-item6.pwml $W/cc_show/$L/*.pwml; echo "EXIT_render=$?"; fi
echo "QUICK_DONE $L"
