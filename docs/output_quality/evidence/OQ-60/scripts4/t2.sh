#!/bin/bash
T=C:/t/vis-runs/scratch/oq/OQ-60/trial
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
P=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
mkdir -p C:/t/bt
"C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/queue.sh OQ-60-t2 OQ-60-t2 900 C:/t/vis-runs/logs/oq/OQ-60-t2.json 2 C:/t/vis-runs/logs/oq/OQ-60-t2.log -- \
  env PYTHONPATH=$T/src T2PW_OFFLINE_CURATOR=1 $PY $P/docs/pwml_recovery_sprint/evidence/bounded_run.py \
  --label OQ-60-t2-inner --timeout 800 --json C:/t/vis-runs/logs/oq/OQ-60-t2-inner.json -- \
  $PY -u $T/docs/pwml_recovery_sprint/evidence/pinned_pytest.py --expect-tree $T \
  --pin-verdict C:/t/vis-runs/logs/oq/OQ-60-t2.pin.json -q --basetemp=C:/t/bt/OQ-60-t2 \
  tests/test_clean_model_sbml.py tests/test_oq_00a_output_checks.py tests/test_oq_13_drawing.py tests/test_oq_20_output_rules.py tests/test_oq_40_rhea_anchoring.py tests/test_oq_50_one_model.py tests/test_oq_60_drawing_completeness.py tests/test_sbml_layout.py tests/test_sbml_render_pathwhiz_like.py tests/test_sbml_vis17_id_guards.py tests/test_vis18_accurate_fallback.py tests/test_vis19_full_name_match.py tests/test_vis20_review_view_ids.py tests/test_vis23_no_failed_fulltext_cache.py tests/test_vis30_sbml_export.py tests/test_vis31_stated_counts.py tests/test_vis37_id_merge.py tests/test_vis37_locations.py tests/test_vis37_sbml_repeated_rows.py tests/test_vis41_dup_state_names.py tests/test_vis44_synonym_merge.py tests/test_vision_bench.py tests/test_vision_checks.py tests/test_vision_diagram.py tests/test_vision_drawing_model.py tests/test_vision_extend_lit.py tests/test_vision_extend_merge.py tests/test_vision_generate.py tests/test_vision_labels.py tests/test_vision_layout.py tests/test_vision_payload.py tests/test_vision_sbgn.py tests/test_vision_scope.py tests/test_vision_side.py tests/test_vision_view.py tests/test_vision_vis38_spine.py tests/test_vision_vis39_reversible.py tests/test_vision_vis40_labels.py tests/test_vision_vis43_autostyle.py tests/test_vision_vis45_nits.py tests/test_vision_vis45_order.py tests/test_vision_vis45_pick.py tests/test_vision_web.py 
