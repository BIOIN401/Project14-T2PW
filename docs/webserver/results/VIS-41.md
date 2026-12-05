# VIS-41: SBML species placed in several places go to "unspecified location"

Branch `vis/vis41-dup-state-names-1205`, base 8235439b. Code commits: 06161ab9 (first fix), 4d679c8e (final rule order).
File boundary kept: `src/t2pw/clean_model/export/sbml.py` and `tests/test_vis41_dup_state_names.py` only.

## Root cause
The VIS-34 assessment (N4) blamed two states of one name. That is not what happens for artemisinin: both "glandular trichome state"
rows resolve to the same place name. The cause is `_Exporter.pick`: an entity with two or more stated placements, used by a step that
gives it no location, got `None` and so the unspecified-location compartment. Artemisinin is placed in "glandular trichomes" and
"cell line". Separately, a repeated state name kept only its last place (`sloc`), so the other places of such a name were lost.

## Rule order (final)
For a reference with no location of its own and several placements:
1. the place of the step's biological state when it is one of the placements; the stated state, else the payload's first state
   (the drawing's default state, via the same `vision.locations.Registry`);
2. the place the step's other participants share;
3. the place all the placements lie in (the parent chain);
4. otherwise unspecified, with a species note listing the candidate places.
Every choice is written in the species' notes. Every place a repeated state name stands for now counts as a placement and has a compartment.

## Changed SBMLs (4 of the 13 compared; all other 9 SBMLs and all 66 non-SBML files byte-identical)
| pathway | before | after | data reason | rule |
|---|---|---|---|---|
| artemisinin | artemisinin in unspecified | glandular trichomes | step state (first state = glandular trichome state) is one of its two placements; drawing draws these reactions there | 1 |
| ceramide-sphingolipid | ceramide in unspecified | endoplasmic reticulum or Golgi apparatus, per step | placed in both; the step's state or its other participants decide | 1, 2 |
| sour-taste | OTOP1 in unspecified | Type III cells | both placements (apical, apical membrane) lie in Type III cells | 3 |
| irinotecan | irinotecan, SN-38, SN-38G in unspecified | irinotecan: blood for one step; the rest stay unspecified with a note | blood/bile/gut lumen candidates; nothing decides most steps | 2, 4 |

Same root cause for all four (multi-placement); each is a correction of an "unspecified" that contradicted a stated placement.

## Numbers
libsbml (package checks): 0 errors on every after-SBML. Warnings per file base -> after: artemisinin 25 -> 25, ceramide 35 -> 34,
irinotecan 29 -> 30, sour-taste 28 -> 28. Chain total 501 -> 503: the extra ones are warning 80601 (species with no initial amount, one per
species), one more species in irinotecan, harmless and the same as every other species. Focused tests 132 passed, 1 skipped, 0 survivors.
New tests: 5 (all pass; 4 fail on the base tree). Evidence: `docs/webserver/evidence/VIS-41/`.

## Drawing agreement
Artemisinin agrees with the drawing (reactions in "glandular trichomes"). Irinotecan does NOT fully agree: the drawing puts these
reactions in liver, but the three compounds are not placed in liver, so rule 1 cannot apply and they stay unspecified. Ceramide and
sour-taste were not compared against the drawing's state places here.

## Dead end
The first version (06161ab9) fell back to "the first stated place" when nothing decided. The review caught that it picked blood over bile
for irinotecan and "cell line" over the drawing's glandular trichomes for artemisinin. Removed in 4d679c8e.

## Out of scope
N6 (complexes and enzymes with no placement at all stay unspecified: nothing to pick from) and N7 (duplicate evidence notes) are not changed.

## Open questions
1. Irinotecan: the reactions' state (liver) is not among the compounds' placements (blood, bile). Option A (now): stay unspecified with a note;
   cheap, honest, but leaves the SBML at odds with the drawing. Option B: for a step whose own state place is a stated place of the
   *reaction* (its other participants sit there), put the compound there too; closer to the drawing, but it states a location the data
   does not give for that compound, so it needs a product ruling.
2. Clean-model reactions lose their `biological_state` (it is empty for artemisinin): the SBML reads the payload's first state as the drawing does.
   A cleaner fix is carrying the state through the builder (outside this task's boundary, `builder.py` is allowed but changes more files).
