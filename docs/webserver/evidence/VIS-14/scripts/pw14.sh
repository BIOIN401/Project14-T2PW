#!/bin/bash
# VIS-14 PathWhiz A/B (project t2pw-pwdraw, patched importer C:/t/pwpr/latest). arm base: base PWMLs; arm head: head PWMLs.
W=C:/t/vis14-work; PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
SL="enterobactin menaquinone chlorophyll"
docker info > /dev/null 2>&1 || { echo "DOCKER_NOT_RUNNING"; exit 3; }
arm() { name=$1; lab=$2
  D=$W/pwab/$name; rm -rf $D; mkdir -p $D
  for s in $SL; do cp $W/show/$lab/$s/pathway.pwml $D/v14_$s.pwml; done
  ls $D/*.pwml > $W/pwab/${name}_list.txt
  $PY -I -X utf8 C:/t/vis-pw2-work/harness/run_import.py --list $W/pwab/${name}_list.txt --screenshots $(cat $W/pwab/${name}_list.txt) \
     --out $W/pw/$name --smpdb-src C:/t/pwpr/latest --work C:/t/pwpr/pwdraw-run
  echo "EXIT_import_$name=$?"
}
arm base base
arm head head
cd C:/t/vis-pw2-work/harness && SMPDB_SRC=C:/t/pwpr/pwdraw-run OUT_DIR=$W/pw/head PWML_DIR=C:/t/vis-pw2-work/harness/pwml_in docker compose -p t2pw-pwdraw down
echo "STACK_DOWN rc=$?"
echo "PW14_DONE"
