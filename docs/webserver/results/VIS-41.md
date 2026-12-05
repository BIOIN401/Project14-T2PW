# VIS-41: SBML species placed in several places go to "unspecified location"

Branch `vis/vis41-dup-state-names-1205`, base 8235439b. Code commits: 06161ab9 (first fix), 4d679c8e (rule order), 33f22550 (state-name lookup, notes), 1369c30a (stated step state decides).
File boundary kept: `src/t2pw/clean_model/export/sbml.py` and `tests/test_vis41_dup_state_names.py` only.

## Root cause
The VIS-34 assessment (N4) blamed two states of one name. That is not what happens for artemisinin: both "glandular trichome state"
rows resolve to the same place name. The cause is `_Exporter.pick`: an entity with two or more stated placements, used by a step that
gives it no location, got `None` and so the unspecified-location compartment. Artemisinin is placed in "glandular trichomes" and
"cell line". Separately, a repeated state name kept only its last place (`sloc`), so the other places of such a name were lost.

## Rule order (final)
For a reaction participant with no location of its own and several placements (single-placement entities and transports are unchanged):
1. the step's STATED biological state decides, even when its place is not among the placements (the reaction happens there and the drawing
   draws it there); the state is looked up with the drawing's own key `t2pw.pwml.ir._norm`, so case and spacing do not matter; the species
   note says "Placed by its step's stated state X; the paper also places it in Y, Z";
   with no stated state, the payload's first state (the drawing's default) decides only when its place is one of the placements;
2. the place the step's other participants share;
3. the place all the placements lie in (the parent chain);
4. otherwise unspecified, with one species note listing the candidate places (no "location not stated" note beside it).
Every place a repeated state name stands for counts as a placement and has a compartment.
Steps whose state name matches exactly already took that state's place before `pick` ran (participant hint), so they never changed.

## Changed SBMLs (4 of 13 compared; the other 9 SBMLs and all 66 non-SBML files are byte-identical)
| pathway | before | after | data reason | rule |
|---|---|---|---|---|
| artemisinin | artemisinin in unspecified | glandular trichomes | the step state (first state) is one of its two placements; the drawing draws these reactions there | 1 (default state) |
| ceramide-sphingolipid | ceramide in unspecified | ER (r_3, r_6, r_10, r_13, r_14), Golgi apparatus (r_7, r_8), lysosome (r_11) | placed in ER and Golgi; r_11 states "Lysosome state", where the drawing puts it | 1 (stated), 2 |
| sour-taste | OTOP1 in unspecified | Type III cells | both placements (apical, apical membrane) lie in Type III cells | 3 |
| irinotecan | irinotecan, SN-38, SN-38G in unspecified | irinotecan in blood for r_3 and r_4 (sibling APC is in blood); r_1, r_6, r_7, r_8 and SN-38, SN-38G stay unspecified with a candidate note | those steps state no biological state; the drawing uses the first state (liver), which is not among the compounds' placements (blood, bile, gut lumen) | 2, 4 |

Same root cause for all four (multi-placement); each unspecified species contradicted a stated placement, so the change is a correction.

## Numbers
- libsbml (package checks): 0 errors on every after-SBML, 504 warnings over 77 files (chain log).
- Per file base -> after: artemisinin 25 -> 25, ceramide 35 -> 35, irinotecan 29 -> 30, sour-taste 28 -> 28. Every delta is warning 80601 (a species
  with no initial amount, one per species): irinotecan gains one species (+1). Ceramide loses the unspecified species and gains the lysosome one (net 0).
  The chain totals 501 -> 503 -> 504 differ between runs only because the rule order changed which species exist; no new kind of warning.
  The +1 of the last run (503 -> 504) is ceramide's new lysosome species (file ceramide-sphingolipid.sbml, id 80601).
- Focused tests on 1369c30a: 136 passed, 1 skipped, 0 survivors. New test file: 9 tests, all pass; on the base tree 6 of the first 7 fail
  (only the same-place test passes there). The case-difference test fails on 4d679c8e.

## Drawing agreement
- Artemisinin agrees (reactions in "glandular trichomes"). Ceramide r_11 now agrees (lysosome, with the stated-state note). Ceramide's other steps,
  and sour-taste, were not compared against the drawing's state places.
- Irinotecan does NOT agree and is left so on purpose: the drawing puts its steps in liver (first-state default), the compounds are not placed
  in liver, and the steps state no biological state. The SBML says only what the compounds' own placements say: blood for r_3 and r_4 (rule 2),
  unspecified with a candidate note for r_1, r_6, r_7, r_8 (and for SN-38, SN-38G).

## Dead ends
- 06161ab9 fell back to "the first stated place" when nothing decided. The review caught it: blood over bile for irinotecan, "cell line" over the
  drawing's glandular trichomes for artemisinin. Removed in 4d679c8e.
- 33f22550 made the state lookup case-insensitive (review B1) but left r_11 in Golgi, because lysosome is not one of ceramide's placements;
  only 1369c30a (stated state decides outside the placements) moved it.

## Out of scope
N6 (complexes and enzymes with no placement at all stay unspecified: nothing to pick from) and N7 (duplicate evidence notes).

## Open questions
1. Steps with no stated biological state, whose default (first) state place is not among the participant's placements (irinotecan: drawing says
   liver; compounds placed in blood, bile, gut lumen). Option A (recommended, now): stay unspecified with a candidate note; honest, cheap, but the SBML
   differs from the drawing for 4 steps. Option B: let the default state decide there too; matches the drawing, but the default is a drawing fallback,
   not data the paper stated for that step, so it needs a product ruling and would also move other pathways with a default-only first state.
2. Clean-model reactions lose their `biological_state` (empty for artemisinin): the SBML reads the payload's first state as the drawing does.
   Carrying the state through `builder.py` would be cleaner but touches more files.
