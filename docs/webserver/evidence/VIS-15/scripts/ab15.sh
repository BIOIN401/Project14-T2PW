#!/bin/bash
# VIS-15 A/B replays (no network, no LLM): 8 showcases + ent-item6 + the 97-PWML corpus through base 357f73c5
# (git archive at C:/t/vis15-work/base) and the head tree C:/t/vis15. usage: ab15.sh HEADLABEL [skipbase]
HL=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W=C:/t/vis15-work; S=C:/t/vis-pw8-work/scripts; H=C:/t/vis15
echo "HEAD $(git -C $H rev-parse HEAD) dirty=$(git -C $H status --porcelain | grep -v '^??' | tr '\n' ' ')"
one() { lab=$1; src=$2
  $PY -I -B -X utf8 $S/show_replay.py --src $src --spec $S/spec.json --out $W/show/$lab > $W/logs/show_$lab.txt 2>&1; echo "EXIT_show_$lab=$?"
  $PY -I -B -X utf8 $S/show_replay.py --src $src --spec $S/spec_item6.json --out $W/show/$lab > $W/logs/item6_$lab.txt 2>&1; echo "EXIT_item6_$lab=$?"
  $PY -I -B -X utf8 $S/timing7.py $src "" c15$lab $W/replay > $W/logs/corpus_$lab.txt 2>&1; echo "EXIT_corpus_$lab=$?"
}
export T2PW_OFFLINE_CURATOR=1
[ "$2" = skipbase ] || one base $W/base/src
one $HL $H/src
git -C $H checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "AB15_DONE"
