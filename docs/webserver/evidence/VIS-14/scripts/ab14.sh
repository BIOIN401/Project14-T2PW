#!/bin/bash
# VIS-14 A/B replays (no network, no LLM): 8 showcases + ent-item6 + the 97-PWML corpus through base 864ee73f
# (git archive at C:/t/vis14-work/base) and the head tree C:/t/vis14. usage: ab13.sh HEADLABEL [skipbase]
HL=$1
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W=C:/t/vis14-work; S=C:/t/vis-pw8-work/scripts; H=C:/t/vis14
echo "HEAD $(git -C $H rev-parse HEAD) dirty=$(git -C $H status --porcelain | grep -v '^??' | tr '\n' ' ')"
one() { lab=$1; src=$2
  export PYTHONPATH=$src T2PW_OFFLINE_CURATOR=1
  $PY -B -X utf8 $S/show_replay.py --src $src --spec $S/spec.json --out $W/show/$lab > $W/logs/show_$lab.txt 2>&1; echo "EXIT_show_$lab=$?"
  $PY -B -X utf8 $S/show_replay.py --src $src --spec $S/spec_item6.json --out $W/show/$lab > $W/logs/item6_$lab.txt 2>&1; echo "EXIT_item6_$lab=$?"
  $PY -B -X utf8 $S/timing7.py $src "" c14$lab $W/replay > $W/logs/corpus_$lab.txt 2>&1; echo "EXIT_corpus_$lab=$?"
  unset PYTHONPATH
}
[ "$2" = skipbase ] || one base $W/base/src
one $HL $H/src
git -C $H checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
echo "AB14_DONE"
