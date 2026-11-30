#!/bin/bash
# VIS-13 PathWhiz A/B (project t2pw-pwdraw, our patched importer C:/t/pwpr/latest, clean dev DB per file).
#  arm base: base PWMLs, standard harness      arm head: head PWMLs, standard harness
#  arm off : head PWMLs, harness copy whose dev DB starts compound ids at 900000 (experiment; see harness_off rake)
# usage: pw13.sh HEADLABEL
HL=$1
W=C:/t/vis13-work; PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
SL="enterobactin menaquinone chlorophyll lipid-a"
docker info > /dev/null 2>&1 || { echo "DOCKER_NOT_RUNNING"; exit 3; }
arm() { name=$1; lab=$2; H=$3
  D=$W/pwab/$name; rm -rf $D; mkdir -p $D
  for s in $SL; do cp $W/show/$lab/$s/pathway.pwml $D/v13_$s.pwml; done
  ls $D/*.pwml > $W/pwab/${name}_list.txt
  $PY -I -X utf8 $H/run_import.py --list $W/pwab/${name}_list.txt --screenshots $(cat $W/pwab/${name}_list.txt) \
     --out $W/pw/$name --smpdb-src C:/t/pwpr/latest --work C:/t/pwpr/pwdraw-run
  echo "EXIT_import_$name=$?"
}
arm base base C:/t/vis-pw2-work/harness
arm head $HL C:/t/vis-pw2-work/harness
arm off $HL $W/harness_off
cd C:/t/vis-pw2-work/harness && SMPDB_SRC=C:/t/pwpr/pwdraw-run OUT_DIR=$W/pw/off PWML_DIR=C:/t/vis-pw2-work/harness/pwml_in docker compose -p t2pw-pwdraw down
echo "STACK_DOWN rc=$?"
# leave the standard rake in the work copy for the next user
cp C:/t/vis-pw2-work/harness/pwml_import.rake C:/t/pwpr/pwdraw-run/lib/tasks/pwml_import.rake; echo "RAKE_RESTORED rc=$?"
echo "PW13_DONE"
