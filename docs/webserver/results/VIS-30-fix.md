# VIS-30-fix: SBML compartment-merge defects

Branch `vis/b5-compfix-1203`, base `dcf2177e`. Code commits `515c6a73`, test follow-up (HEAD at proof time `97ee14b5`).
Files: `src/t2pw/clean_model/export/sbml.py`, `tests/test_vis30_sbml_export.py`.

## What changed
1. `_compartments`: two names are never put in one merged group when any transport has one as from-side and the other as
   to-side (the later name gets its own compartment; insertion order, deterministic). A transport stays a real move between
   two compartments (two species, both stated sides present).
2. Every location record of a merged group is kept (`comps[k]["objs"]`, first record primary for id/name): evidence
   paragraphs (deduped), ids/db items (`ids_for` now accumulates into one `_Ids`, which dedupes ids), layer elements,
   `t2pw:kind` (deduped by text), `t2pw:parent` and isPartOf (rdf dedupes identical resources). Nothing invented.
3. Two tests added (existing assertions untouched).

## Fail-before / pass-after
Both new tests FAIL on `dcf2177e` sbml.py (isolated tree, own pytest.ini rootdir; evidence `fail-before.log`: 2 failed) and
PASS after. Dead end: my first before-run imported the worktree src through pytest.ini `pythonpath = src`, so it tested the
new code; also my first test expectation (cytosol compartment) was wrong because cytosol correctly joins cytoplasm.

## Numbers
- Focused (10 files): 177 passed, 2 skipped, survivors 0, BW_EXIT=0 (`focused.log`).
- Regen of the 9 served formats vs the previous set: .pwml 9/9 SAME, .kgml 9/9 SAME, .sbgn 9/9 SAME. SBML 8/9 SAME,
  1 DIFF (menaquinone). SBML errors 0 on 9/9 (`validate.json`); no reaction/transport lost (15 reactions both).
- menaquinone.sbml DIFF: the data has transport t_2 "DHNA export" with stated sides cytoplasm -> intracellular. Before, the
  two merged and the transport read `s_1_intracellular -> s_1_intracellular`. Now compartments are cytoplasm and intracellular
  (4 total instead of 3), t_2 goes `s_1_cytoplasm -> s_1_intracellular`. Side effect: 5 compound entities placed in the paper's
  cytoplasm have no reaction there, so `unusedEntities` grows 7 -> 12 (no species lost; they were in intracellular before only
  by the merge). libsbml warnings 26 -> 30 (no errors).
- `run_info.json` differs only by tree path.

## Open questions for the PO
1. Should cytosol / cytoplasm / intracellular be one SBML compartment at all (VIS-30 rule 4)?
   - A: keep merge with the transport exception (this fix). Cheap; merged output stays compact; a paper that writes
     "cytoplasm -> intracellular" still shows a visible but arbitrary split.
   - B: never merge, one compartment per spelling. Most faithful to the paper; more compartments and more duplicated
     species, and downstream tools see "cytosol" and "cytoplasm" as different places.
   - C: merge only the exact SYNONYM_FAMILY (cytosol=cytoplasm), never the broader "intracellular". Middle path; needs a
     small table change in render.py (out of this boundary).
2. When a transport joins two spellings, the earlier-seen one wins the merged group and the later one stands alone, so which
   spelling is "apart" depends on data order. Is that acceptable, or should the transport's from-side always take the group?
