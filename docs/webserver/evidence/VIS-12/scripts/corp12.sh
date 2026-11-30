#!/bin/bash
B="C:/Program Files/Git/bin/bash.exe"
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
W8=C:/t/vis-pw8-work; W=C:/t/vis-pw12-work
"$B" $W8/scripts/corpus.sh c12base C:/t/vis-pw12-base/src
"$B" $W8/scripts/corpus.sh c12head C:/t/vis-pw12/src
unset PYTHONPATH
$PY -I -X utf8 $W/content_check11.py $W8/replay/c12base/pwml $W8/replay/c12head/pwml $W/metrics/cc12_corpus.json
$PY -I -X utf8 $W/content_check11.py $W8/replay/c12base/pwml $W8/replay/c12head/pwml $W/metrics/cc12_corpus_strict.json strict | head -c 300
$PY -I -X utf8 $W8/scripts/m8.py $W/metrics/m_corp_c12base.json $W8/replay/c12base/pwml/*.pwml
$PY -I -X utf8 $W8/scripts/m8.py $W/metrics/m_corp_c12head.json $W8/replay/c12head/pwml/*.pwml
echo CORP12_DONE
