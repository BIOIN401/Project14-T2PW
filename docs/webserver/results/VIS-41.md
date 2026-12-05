# VIS-41: SBML species placed in several places go to "unspecified location"

Branch `vis/vis41-dup-state-names-1205`, base 8235439b. Code commits: 06161ab9 (first fix), 4d679c8e (rule order), 33f22550 (state-name lookup, notes).
File boundary kept: `src/t2pw/clean_model/export/sbml.py` and `tests/test_vis41_dup_state_names.py` only.

## Root cause
The VIS-34 assessment (N4) blamed two states of one name. That is not what happens for artemisinin: both "glandular trichome state"
rows resolve to the same place name. The cause is `_Exporter.pick`: an entity with two or more stated placements, used by a step that
gives it no location, got `None` and so the unspecified-location compartment. Artemisinin is placed in "glandular trichomes" and
"cell line". Separately, a repeated state name kept only its last place (`sloc`), so the other places of such a name were lost.

## Rule order (final)
For a reference with no location of its own and several placements:
1. the place of the step's biological state when it is one of the placements; the stated state (looked up with the drawing's own
   key `t2pw.pwml.ir._norm`, so case and spacing do not matter), else the payload's first state (the drawing's default state);
2. the place the step's other participants share;
3. the place all the placements lie in (the parent chain);
4. otherwise unspecified, with one species note listing the candidate places (no "location not stated" note beside it).
Every choice is written in the species' notes. Every place a repeated state name stands for counts as a placement and has a compartment.

## Changed SBMLs (4 of 13 compared; the other 9 SBMLs and all 66 non-SBML files are byte-identical)
| pathway | before | after | data reason | rule |
|---|---|---|---|---|
| artemisinin | artemisinin in unspecified | glandular trichomes | the step state (first state) is one of its two placements; the drawing draws these reactions there | 1 |
| ceramide-sphingolipid | ceramide in unspecified | endoplasmic reticulum (r_3, r_6, r_10, r_13, r_14), Golgi apparatus (r_7, r_8, r_11) | placed in both; the step's state or its other participants decide | 1, 2 |
| sour-taste | OTOP1 in unspecified | Type III cells | both placements (apical, apical membrane) lie in Type III cells | 3 |
| irinotecan | irinotecan, SN-38, SN-38G in unspecified | irinotecan in blood for r_3 and r_4 (the CYP3A4 and CYP3A5 steps); r_1, r_6, r_7, r_8 and SN-38, SN-38G stay unspecified with a candidate note | blood/bile/gut lumen candidates; only r_3 and r_4 have a sibling in blood | 2, 4 |

Same root cause for all four (multi-placement); each unspecified species contradicted a stated placement, so the change is a correction.

## Numbers
- libsbml (package checks): 0 errors on every after-SBML, 503 warnings over 77 files (chain log, same base run).
- Per file base -> after: artemisinin 25 -> 25, ceramide 35 -> 34, irinotecan 29 -> 30, sour-taste 28 -> 28. All deltas are warning 80601 (a
  species with no initial amount): ceramide loses one species (-1), irinotecan gains one (+1). The first run's 501 and the later 503 differ
  because the rule order changed which species exist, not because of any new kind of warning.
- Focused tests on 33f22550: 134 passed, 1 skipped, 0 survivors. New test file: 7 tests, all pass; on the base tree 5 of 7 fail
  (the same-place test and the rule-two test that the base also happens to satisfy pass there). The case-difference test fails on 4d679c8e.

## Drawing agreement
- Artemisinin agrees with the drawing (reactions in "glandular trichomes").
- Irinotecan does NOT agree: the drawing puts these reactions in liver, but the compounds are not placed in liver, so rule 1 cannot apply.
  The SBML puts irinotecan in blood for r_3 and r_4 (rule 2, the sibling APC is in blood) and leaves it unspecified for r_1, r_6, r_7, r_8.
- Ceramide r_11 "Glucosylceramide hydrolysis" (state "Lysosome State", the state list has "lysosome state"): the review (B1) expected it in
  lysosome. The case-insensitive lookup was added and is tested, but the pathway output did not change: ceramide is not placed in lysosome
  (placements: ER, Golgi apparatus, medial Golgi), so rule 1 cannot apply, and rule 2 still puts r_11 in Golgi (its sibling is there). The
  drawing puts it in lysosome. This is the same situation as irinotecan and is open question 1.
- Sour-taste was not compared against the drawing's state places.

## Dead ends
- 06161ab9 fell back to "the first stated place" when nothing decided. The review caught it: blood over bile for irinotecan, "cell line" over the
  drawing's glandular trichomes for artemisinin. Removed in 4d679c8e.
- The exact-name state lookup of rule 1 (B1) was replaced in 33f22550 by the drawing's key; it fixes a real bug class but not r_11.

## Out of scope
N6 (complexes and enzymes with no placement at all stay unspecified: nothing to pick from) and N7 (duplicate evidence notes).

## Open questions
1. Steps whose state place is NOT one of the compound's stated placements (irinotecan: liver vs blood/bile; ceramide r_11: lysosome vs ER/Golgi).
   Option A (recommended, now): keep rules 2-4, so the SBML says only what the compound's own placements say; honest, cheap, but the SBML and
   drawing differ for these steps. Option B: put the compound where the step's own state puts it; matches the drawing, but states a place the
   data does not give for that compound, so it needs a product ruling. Option C: also make ceramide r_11 unspecified (rule 2 uses a
   sibling that the step's own state contradicts); cost: ceramide's Golgi species would lose one step.
2. Clean-model reactions lose their `biological_state` (empty for artemisinin): the SBML reads the payload's first state as the drawing does.
   Carrying the state through `builder.py` would be cleaner but touches more files.
