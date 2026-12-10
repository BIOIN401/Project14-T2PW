#!/bin/bash
# usage: existing.sh TREE RUNID [extra files]
T=$1; R=$2; shift 2
bash_run=C:/t/vis-runs/scratch/oq/OQ-15/run_focused.sh
"C:/Program Files/Git/bin/bash.exe" $bash_run $T $R \
  tests/test_compound_resolution_extraction.py tests/test_vis18_accurate_fallback.py \
  tests/test_c030_canonical_identity_fallback.py tests/test_c078_refusal_durable_through_resolution.py \
  tests/test_prefreeze_compound_resolution.py tests/test_prefreeze_third_export_seam.py \
  tests/test_c096_explicit_no_resolver.py tests/test_orch764_class_term_not_narrowed.py \
  tests/test_compound_db_match_admission.py tests/test_final_payload_fill.py tests/test_final_payload_meta.py \
  tests/test_final_payload_default_seam.py tests/test_oq_11_name_index.py tests/test_vis30_sbml_export.py "$@"
