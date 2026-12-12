#!/bin/bash
# OQ-00c-f10 focused run on the committed MERGE tree (oq/integration merged into oq/OQ-00c-kit-followups), one heavy-lock hold (via queue.sh). Test-only: no tree file is edited.
# new:    00a + 00c tests, plus the integration tests that touch the SBML/drawing the checker reads (OQ-60, 61, 70, 70b, clean_model_sbml, vis30, vis31).
# old:    the 00c tests alone against the OQ-00a code (15316a65 exported to scratch): each is expected to fail except the "(guard)" ones.
# prev:   the 00c tests alone against the code of round 4 (ed4dad04 exported to scratch): the review4_ and row5_ tests are expected to fail, the rest pass.
# vision: the vision chunk exactly as suite2.sh runs it.
# ruff:   fatal lint (E9,F63,F7,F82) on the changed files.
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
MAIN=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
BR=$MAIN/docs/pwml_recovery_sprint/evidence/bounded_run.py
T=C:/t/oq/OQ-00c
OLD=C:/t/vis-runs/scratch/oq/OQ-00c/old
PREV=C:/t/vis-runs/scratch/oq/OQ-00c/prev4
BT=C:/t/bt/OQ-00c-f10
LOGDIR=C:/t/vis-runs/logs/oq
mkdir -p $BT $LOGDIR
PP="$PY -u $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T"

echo "== tree $T"
echo "HEAD $(git -C $T rev-parse HEAD)"
echo "STATUS_BEGIN"; git -C $T status --porcelain; echo "STATUS_END"

cd $T
export PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1

echo "== new"
$PY $BR --label OQ-00c-f10-new --timeout 900 --json $LOGDIR/OQ-00c-f10-new.json -- \
  $PP --pin-verdict $LOGDIR/OQ-00c-f10.new.pin.json -q -rf --basetemp=$BT/new \
  tests/test_oq_00a_output_checks.py tests/test_oq_00c_output_checks.py \
  tests/test_oq_60_drawing_completeness.py tests/test_oq_61_cycle_ring.py tests/test_oq_70_sbml_completeness.py tests/test_oq_70b_agree.py \
  tests/test_clean_model_sbml.py tests/test_vis30_sbml_export.py tests/test_vis31_stated_counts.py
echo "EXIT_new=$?"

echo "== old code (15316a65) against the 00c tests"
rm -rf $OLD; mkdir -p $OLD/tests
git -C $T archive 15316a65 src | tar -x -C $OLD
cp $T/tests/test_oq_00c_output_checks.py $OLD/tests/
cd $OLD
PYTHONPATH=$OLD/src $PY $BR --label OQ-00c-f10-old --timeout 300 --json $LOGDIR/OQ-00c-f10-old.json -- \
  $PY -m pytest -q -rf -p no:cacheprovider --basetemp=$BT/old tests/test_oq_00c_output_checks.py
echo "EXIT_old=$?"
cd $T

echo "== prev code (ed4dad04, round 4) against the 00c tests"
rm -rf $PREV; mkdir -p $PREV/tests
git -C $T archive ed4dad04 src | tar -x -C $PREV
cp $T/tests/test_oq_00c_output_checks.py $PREV/tests/
cd $PREV
PYTHONPATH=$PREV/src $PY $BR --label OQ-00c-f10-prev --timeout 300 --json $LOGDIR/OQ-00c-f10-prev.json -- \
  $PY -m pytest -q -rf -p no:cacheprovider --basetemp=$BT/prev tests/test_oq_00c_output_checks.py
echo "EXIT_prev=$?"
cd $T

echo "== vision"
$PY $BR --label OQ-00c-f10-vision --timeout 1200 --json $LOGDIR/OQ-00c-f10-vision.json -- \
  $PP --pin-verdict $LOGDIR/OQ-00c-f10.vision.pin.json -q -rf --basetemp=$BT/vision \
  $(ls tests/test_vision_*.py)
echo "EXIT_vision=$?"

echo "== ruff"
$PY -m ruff check --select E9,F63,F7,F82 $T/src/t2pw/vision/checks/output_checks.py $T/tests/test_oq_00a_output_checks.py $T/tests/test_oq_00c_output_checks.py
echo "EXIT_ruff=$?"

echo "OQ00C_F10_DONE"
