VERDICT: CHANGES
Reviewed: oq/OQ-16-alias-merge bc344d666dd7429dabb6dfbbcc09cf687e549b3a..8ac1a96013265f2ddb649445694b86f716c4fc25 (review 1, fresh)
Probes (offline, bounded_run, 0 survivors, base = scratch worktree @ bc344d66): C:/t/vis-runs/scratch/oq/review-OQ-16/probe.py -> probe-base.txt / probe-tip.txt; pairs.py -> pairs-*.txt; keyorder.py.

Findings (most severe first):
  1. [blocking] src/t2pw/pipeline/process_normalizer.py:718-720: `identity_admission` is carried whole, whatever crossed in
     `rejected_mapped_ids`. honoured_refused_ids (compound_resolution.py:490-503) applies its `details[]` to the MERGED refusal
     dict, so the extra's note re-classifies the primary's own refusals.
     Failure scenario (probe 2): primary rejected {kegg: C1} by the name gate (no identity_admission), extra rejected the same
     C1 under identity_not_supported_by_source. Base full-name-first: honoured {kegg: [c1]}. Tip: honoured {} -> OQ-15's strip
     and final_payload's `refused_id_value` / `refused_row_synonym_match` no longer stop C1. That un-refuses, against required behaviour 4.
     Same root, second symptom (probe 3, real biotin rows 4+8): dethiobiotin carries no refused entry (all 8 narrowed) but gets a
     note listing 8 "withheld" ids it ships. map_ids._mapping_lineage_facts then flips review_required False -> True. Its
     uncertainty text says the ids are "recorded under rejected_mapped_ids", which is false.
     Fix: carry `identity_admission` only for the identifiers actually carried and not already in the primary's own
     `rejected_mapped_ids`. Filter `withheld` and each `details[].identifiers` to them, drop emptied details, carry nothing if
     none are left. That also answers RESULT open question 3. Add one test per symptom.
  2. [should-fix] process_normalizer.py:703-709,756: the narrowing reads `out`, which already holds the extra's `mapped_ids`
     merge and top-level keys when extra's `mapped_ids` key comes before `mapping_meta`. In the real final_mapped rows, 3 of 83
     have that key order. An extra that still ships the id it refused (e.g. an id put back upstream) then loses its refusal,
     and the result depends on dict key order (probe 1: kegg C14819 not carried; the same row with keys swapped: carried).
     The docstring says "the primary row itself". Fix: build `shipped` from the `primary` argument, not `out`, and add a test
     with `mapped_ids` before `mapping_meta`.
  3. [should-fix] process_normalizer.py:718-720: `full_name` is carried whenever the primary lacks one, whatever its decision
     (confirmed / kept / none / not_checked). Required behaviour 4 says an extra with no refusal must give a byte-identical
     result, but every live abbreviation fold now gains this note. No id effect: the only readers set or pop it
     (map_ids.py:13019/13021). Fix: carry it only when `decision == "refused"`, plus a test.
  4. [should-fix] docs/output_quality/results/OQ-16.md:91-93: open question 3 says "no id effect either way". Finding 1 shows
     that is not true. The doc also leaves out a design cost: a carried alias-only refusal reaches the namespace-level C-078
     veto (compound_resolution.py:709-711) and the row-level `refused_row_synonym_match` (final_payload.py:199-201). So it can
     block a correct DB admission or ChEBI fill on an unmapped full-name row. Abbreviation-first order already does this today.
     Record it as an open question with that cost.
  5. [nit, pre-existing, not this change] biotin final_mapped holds same-name pairs (KAPA rows 2/7, dethiobiotin rows 4/8)
     that audit-repair `add` patches created after Stage 3. D-120 skips identical names (strict_quarantine.py:2068), and the IR
     keeps the first row. The delivered biotin.sbml has one species each. The second row's record (KAPA kegg C01092 refusal) is
     dropped there, with no output change in biotin. Worth a separate ticket, not an OQ-16 defect.

Checked and found sound:
  - The cause is real and the fix is general (no name, pathway or paper matching). Both callers get it unedited
    (`_dedupe_named_rows` :788, strict_quarantine.py:2078). No other caller in src/ or tests/.
  - Boundary: process_normalizer.py, the new tests/test_oq_16_*.py, and docs only. No existing or golden-seam test edited.
    OQ-14/OQ-15 code untouched. No cache, secret or quarantine_report file.
  - Tests test something. By reading the base source, 9 of 11 fail on base (both orders, dedupe, D-120, merge/clash,
    narrowing x2, mutation, protein). The 2 "unchanged" pins pass on base by design.
  - Runner logs: OQ-16-f1 at HEAD 8ac1a960 (clean tree) is 336 passed / 3 failed. The 3 failures are the same
    test_compound_resolution_extraction.py ids as base (oq16-base.log 325/3). Suite OQ-16-s1 matches what you listed
    (SMOKE 511; golden 2/8/4/24; eq 8/14/6; vision 456+1s; web 85; 0 survivors).
  - Study replay re-run by me on base and tip: output is byte-identical to the worker's study-base/tip.txt. Only the 2 biotin
    rows change; no id or status changes anywhere.
  - No drawing or SBML code reads `rejected_mapped_ids`, `identity_admission` or `mapping_meta.full_name`.
  - Merge preview into oq/integration c48ff178: clean. OQ-40's src changes do not overlap.
Not checked: the check-kit drawing/SBML replay (the worker reports the kit cannot import in the base tree; I did not retry);
  the real DHAA/DTB fold (saved runs predate OQ-14; left to OQ-80); I did not execute the new test file against base source
  (reasoned only).
