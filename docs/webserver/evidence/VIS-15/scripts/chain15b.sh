#!/bin/bash
# VIS-15 re-record: each fixture's app arm with the change off (must reproduce the old pins) and on (+ --write).
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe; W=C:/t/vis15-work; S=$W/scripts; O=$W/rerecord
export T2PW_OFFLINE_CURATOR=1
echo "HEAD $(git -C C:/t/vis15 rev-parse HEAD)"; git -C C:/t/vis15 status --porcelain
$PY -I -u $S/rerecord15.py sour $O/sour old > $W/logs/rr_sour_old.log 2>&1; echo "EXIT_sour_old=$?"
$PY -I -u $S/rerecord15.py sour $O/sour new --write > $W/logs/rr_sour_new.log 2>&1; echo "EXIT_sour_new=$?"
# farnesol: PYTHONHASHSEED must be set at interpreter start (harness.SECOND_CASE), which -I would ignore
PYTHONHASHSEED=0 $PY -u $S/rerecord15.py farnesol $O/farnesol old > $W/logs/rr_far_old.log 2>&1; echo "EXIT_far_old=$?"
PYTHONHASHSEED=0 $PY -u $S/rerecord15.py farnesol $O/farnesol new --write > $W/logs/rr_far_new.log 2>&1; echo "EXIT_far_new=$?"
grep -h "^RESULT\|sha256\|WROTE\|message:" $W/logs/rr_*.log
git -C C:/t/vis15 checkout -- data/enrichment_cache.json data/id_mapping_cache.json 2>/dev/null
"C:/Program Files/Git/bin/bash.exe" $S/focused15.sh b 8
echo "CHAIN15B_DONE"
