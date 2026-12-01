#!/bin/bash
# VIS-18 A/B replays (no network, no LLM; VIS-17 replay scripts unchanged): 8 showcases + ent-item6 + the 97-PWML corpus
# through base 9c559e30 and head (both git archives under C:/t/vis18-work). Also writes ours.sbml and json_to_sbml output.
# usage: ab18.sh HEADLABEL HEADSHA [skipbase]
HL=$1; HS=$2
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W=C:/t/vis18-work; S=C:/t/vis-pw8-work/scripts; M=$W/ab/scripts
echo "BASE archive 9c559e30; HEAD archive $HS"
one() { lab=$1; src=$2
  export PYTHONPATH=$src T2PW_OFFLINE_CURATOR=1
  mkdir -p $W/ab/show/$lab $W/ab/logs
  $PY -B -X utf8 $M/show_replay17.py --src $src --spec $S/spec.json --out $W/ab/show/$lab > $W/ab/logs/show_$lab.txt 2>&1; echo "EXIT_show_$lab=$?"
  $PY -B -X utf8 $M/show_replay17.py --src $src --spec $S/spec_item6.json --out $W/ab/show/$lab > $W/ab/logs/item6_$lab.txt 2>&1; echo "EXIT_item6_$lab=$?"
  $PY -B -X utf8 $M/replay97_17.py --src $src --label c18$lab --out $W/ab/replay > $W/ab/logs/corpus_$lab.txt 2>&1; echo "EXIT_corpus_$lab=$?"
  unset PYTHONPATH
}
[ "$3" = skipbase ] || one base $W/base/src
one $HL $W/head/src
echo "AB18_DONE"
