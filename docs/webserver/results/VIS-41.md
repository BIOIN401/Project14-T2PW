# VIS-41: SBML species placed in several places go to "unspecified location"

Branch `vis/vis41-dup-state-names-1205`, base 8235439b. Code commits: 06161ab9 (first fix), 4d679c8e (rule order), 33f22550 (state-name lookup, notes),
1369c30a (stated step state decides), 25bef521 (the step's state is read once, as the drawing reads it; final).
File boundary kept: `src/t2pw/clean_model/export/sbml.py` and `tests/test_vis41_dup_state_names.py` only.

## Root cause
The VIS-34 assessment (N4) blamed two states of one name. That is not what happens for artemisinin: both "glandular trichome state"
rows resolve to the same place name. Two defects in `sbml.py`:
1. `_Exporter.pick`: an entity with two or more stated placements, used by a step that gives it no location, got `None` and so the
   unspecified-location compartment (artemisinin: placed in "glandular trichomes" and "cell line").
2. A step's state name was matched to a place by exact string only, while the drawing reads it with `pwml.ir._norm` and also by location
   name and "<name> state". A state spelled "Lysosome state" for "lysosome state" (ceramide r_11), or "Synaptic vesicle state" (sour-taste
   t_6), resolved to nothing in the SBML but to a place in the drawing. A repeated state name also kept only its last place.

## Final rule
The step's state is resolved ONCE (`_Exporter._one`): exact name, else the drawing's `_norm` key, else the one state at a location of that name,
else "<name> state"; None when it gives nothing or several places. That single result feeds the participants' sides (`_at`, used by reactions
and transports), the modifier hint and the reaction note, so the reactants, products and enzymes of a step share one place. For a participant with
several placements and no place of its own (`pick`):
1. when the step states no state, the payload's first state (the drawing's default) decides if its place is one of the placements;
2. the place the step's other participants share (skipped when the step states a state that resolves to nothing);
3. the place all the placements lie in (the parent chain);
4. otherwise unspecified, with one species note listing the candidate places.
A stated state that resolves to nothing is visible: the reaction note says it matches no state of the paper's list.
Every place a repeated state name stands for counts as a placement and has a compartment. A participant with a single placement keeps it, unless its step's stated state, now resolved the drawing's way, places
it elsewhere. That happens in ceramide r_11, where glucosylceramide moves from Golgi to lysosome with the step.
Opus review 3 (APPROVE WITH NITS, `C:/t/vis-runs/scratch/sm-r2/review41/REVIEW3.md`) leaves one follow-up, N5: the
placement loop still matches state names exactly, so ceramide's note lists only "ER and Golgi" and omits its
"Lysosome state" placement. No species moves because of it.

## What changed (4 SBMLs of 13 compared; the other 9 SBMLs and all 66 non-SBML files are byte-identical)
Changed reactions and species, from the diffs (`evidence/VIS-41/changes.md`):
| pathway | changed | before -> after | data reason |
|---|---|---|---|
| artemisinin | r_9 (artemisinin product) | unspecified -> glandular trichomes | no stated state: the first state is one of its two placements; the drawing draws the reactions there |
| ceramide-sphingolipid | r_10, r_13, r_14 (ceramide) | unspecified -> endoplasmic reticulum | first (default) state is ER, one of its placements |
| | r_11 glucosylceramide hydrolysis (ceramide and glucosylceramide) | ceramide unspecified, glucosylceramide Golgi -> both lysosome; note "Location (from the paper's biological state Lysosome state): lysosome." | the step states "Lysosome state" (state list: "lysosome state"); the drawing puts both in lysosome |
| sour-taste | OTOP1 as modifier on t_1, t_3, t_5 (transports) | unspecified -> Type III cells | both placements (apical, apical membrane) lie in Type III cells (rule 3); the transport's own state is Type III cells |
| | t_6 5-HT release (from side) | unspecified -> synaptic vesicles (Type III cells) | the transport's from_biological_state is "Synaptic vesicle state" (the list has "synaptic vesicle state"); t_4 already uses that state; the drawing resolves it case-insensitively |
| irinotecan | r_3, r_4 (irinotecan) | unspecified -> blood | sibling APC is in blood (rule 2); r_1, r_6, r_7, r_8 and SN-38, SN-38G stay unspecified with a candidate note |
Same root cause for ceramide r_11, sour-taste t_6 (state name read differently from the drawing) and for the rest (multi-placement). Each is a correction of an
"unspecified" that contradicted stated placements or a stated state. Transports: `_at` serves transports too, so a transport that names its state by
case or location name now resolves the drawing's way (sour-taste t_6); transports whose state names match exactly do not change.

## Numbers
- libsbml (package checks): 0 errors on every after-SBML. Warnings over the 13 SBMLs: base 503, after 503 (net 0).
- Per file base -> after: artemisinin 25 -> 25; ceramide 35 -> 36 (+1 warning 80601: the lysosome species for glucosylceramide); irinotecan 29 -> 30 (+1,
  80601: the blood species); sour-taste 28 -> 26 (-1 80601, -1 80501: the unspecified species and the unspecified compartment are gone).
  The earlier totals (501, 503, 504) came from intermediate rules; they are not a regression.
- Focused tests on 25bef521: 137 passed, 1 skipped, 0 survivors. The new test file has 10 tests, all pass; on the previous code the three
  stated-state tests fail; on the base tree all but the same-place test fail.

## Drawing agreement
- Artemisinin r_9, ceramide r_10, r_11, r_13, r_14, sour-taste OTOP1 (t_1, t_3, t_5) and t_6 agree with the drawing.
- Irinotecan does NOT agree and is left so on purpose (open question 1).

## Dead ends
- 06161ab9 fell back to "the first stated place" when nothing decided (blood over bile for irinotecan, "cell line" over the drawing's glandular
  trichomes for artemisinin). Removed in 4d679c8e.
- 33f22550 made only the placement rule case-insensitive, and 1369c30a added a "stated state decides outside the placements" branch to `pick`.
  Both left the reaction's other participants reading the exact name (glucosylceramide stayed in Golgi, the note still said "not stated").
  Replaced in 25bef521 by one reading of the state for every use; that branch was dead and is deleted.

## Out of scope
N6 (complexes and enzymes with no placement at all stay unspecified: nothing to pick from) and N7 (duplicate evidence notes).
Known nit (N4 of the review, unchanged): `ambig` is keyed (entity, place), so a second note for the same species in the same place overwrites the first.

## Open questions
1. Steps with no stated biological state, whose default (first) state place is not among a participant's placements (irinotecan: the drawing says liver;
   the compounds are placed in blood, bile, gut lumen). Option A (recommended, now): stay unspecified with a candidate note; honest and cheap, but the
   SBML differs from the drawing for r_1, r_6, r_7, r_8. Option B: let the default state decide there too; matches the drawing, but the default is a
   drawing fallback, not data the paper stated for that step, so it needs a product ruling and would also move other pathways with a default-only first state.
2. The clean-model reaction carries no `biological_state` for artemisinin because the payload reaction states none (nothing is lost); the SBML reads the
   payload's first state as the drawing does. Carrying a "default state" through `builder.py` would make that explicit but touches more files.
