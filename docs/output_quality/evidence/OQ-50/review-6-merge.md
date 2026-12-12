VERDICT: APPROVE

# OQ-50, review 6: the merge (code head `5460a21c`)

Reviewer: independent, read only. Tree `C:/t/oq/OQ-50m`, branch `oq/OQ-50-merged2`. Parents: `oq/OQ-50-one-model` `885728ad`, `oq/train-1` `fa8ae39c`, merge base `8d4bc9b7`.
Scripts, source copies and raw comparison output: `C:/t/vis-runs/scratch/oq/OQ-50m/rv1/`. Renders: `C:/t/vis-runs/out/oq/rv6-{mrg,ptr,p50}-{off,on}` (mrg = merged, ptr = train, p50 = OQ-50 alone).
The branch moved to `e921a18b` (OQ-50m5) while my renders waited. Of that delta I read only the merge hunks of `89e8bcd5` and `e921a18b` (the one `sbml.py` conflict is resolved correctly). F2 and OQ-12b themselves, and any run at `e921a18b`, are not covered by this verdict.

No blocking finding: no wrong or lost statement in the model or the SBML, no drawing that disagrees with its SBML, no new false claim about the paper, no crash.
S1 is close to the line. Its arrowhead part exists on OQ-50 alone (urea), which is approved. Its "or" part needs consolidation, which is off.

## 1. Nothing of either parent is lost

Function-by-function three-way comparison and a line census per file (`fn3.py`, `lost.py`), then every differing hunk read.

| item | result |
|---|---|
| files that differ from both parents | `sbml.py`, `sbml_layout.py`, `final_payload_reactions.py` (only `_Places`), `final_payload_stages.py`, `consistency.py`, `output_checks.py`, `diagram.css`, `render.py`, `selfcheck.py`, `drawing_model.py` |
| `clean_model/builder.py` | the train's version, whole; OQ-50 did not touch it |
| OQ-50 | species loop, `UNSPEC_ID`, place basis, known place, one modifier set per cargo: present |
| OQ-70b / F5 / OQ-43 | `NOT_STATED_ON` and `notOnBecause`; `noDatabaseId`; the key list and the two-way reading: present |
| OQ-72 | `direction_stated`, `directionStated`, `dir`, `dq` present; direction marks equal the train's on all 7 payloads, both modes |
| OQ-71 | fail-closed sign: "does not activate" stays unsigned in the SBML; `regulatedBy` / `regulatesTransporterOn` also written for several cargos, which the train alone does not do |
| OQ-00c | alias, head and place-recall fixes in `output_checks.py` present |
| interface label | one helper, `iface_label_x`, used at both places |

The train helpers that are gone (`_lookup`, `_reg_place`, `_place_basis`, the synonym loop of `_no_id`) are replaced by OQ-50's resolution.

## 2. The commits in neither parent

- `d58cc591` (two side stubs pulled apart): correct and harmless. On 13 real payloads in 3 styles (39 drawings, kits OQ50m3 and OQ50m3-nine) it never fires; only the crowded test needs it.
- `0bce688d` (default-location state keeps the whole-cell key): correct. "cell" and `__auto_state__` give the train's key and the train's merges. No payload of the set has a marked default state. See S4 and N1.
- Evil-merge hunks of `bfa09271`, `519cac49`, `a778c061`: read, correct. `5460a21c` has none.

## 3. Renders

13 payloads on the merged tree and 7 on each parent, with both stages off and with both on. No `error.txt` in any of the 54 runs.
My own comparison (`cmp.py`) reads entities, names, places, steps, catalysts, regulators, signs, directions and coefficients out of `auto.svg` and `served.sbml`, not through the kit's checks.

| drawing against SBML, mismatches | merged | train |
|---|---|---|
| on, 13 payloads | 0 | artemisinin 50, irinotecan 27, biotin 5, enterobactin 3, chlorophyll 1, urea 1, sour-taste 0 |
| off, 13 payloads | 0 real (lipid-a R8 is an artefact of my script: one drawn step stands for two) | not used |

- Merged against OQ-50 alone, stages off (`xcmp.py`): same steps, names, places and compartments on all 7. The only differences are what the train adds: OQ-70 regulators and the SBO terms of regulators and transporters.
- Merged against the train, stages on: same steps and participants. Differences are OQ-50's names ("CPS1" for the long UniProt name, "biotin" where the old payload says "glycogen") and places ("location not stated" for the default "cell").
  In biotin a different duplicate transport is folded, because OQ-50 reads the state named "extracellular" as extracellular. Two transports remain on both sides.
- Consolidation merges the same steps on both trees in the other six payloads.
- Kit checks on the merged tree: `drawing_vs_sbml` 0 and `names` 0 on all 13, both modes. Train: 59 / 35 / 32 / 4 / 1 on artemisinin, chlorophyll, irinotecan, enterobactin, urea (on).
- Pictures looked at, merged, on: urea_cycle, irinotecan, artemisinin, biotin, sour-taste, chlorophyll. Off: urea_cycle, irinotecan, biotin, artemisinin (sour-taste is byte-identical on and off). Parents: artemisinin only.

## 4. Tests

I read every test edit against both parents. Each follows OQ-50 (names, places, "location not stated", stage list). No test file is removed and I found no real weakening.
`test_oq_60::test_6b` lost "no basis anywhere: nothing marked", which can no longer occur; it now asserts a basis on every step.
Pin checked: the merged SVG equals the pinned hash and differs from the train's by one CSS line.

Counts read by me in the worker's logs at `5460a21c` (I did not run them): focused 1776 passed 1 skipped, 306 passed 1 skipped, 137 passed, 91 passed; SMOKE 511; golden 2 / 8 / 4 / 24; vision 461 passed 1 skipped; web 84, the same as the train (TR2).
Equivalence: 5 + 2 + 1 failed, 8 passed in the second run file. The eight names are the eight recorded for the base in `OQ-50.md`. OQ-12b is meant to clear them; I did not check that.

## 5. Findings

**[should-fix] S1. The new step caption hides marks of the same step.**
The "place: not stated" caption was coded by OQ-60 and gets its data only now, from OQ-50. It is drawn over whatever lies under the step (`render.py` 3251; `clear_stub_slots` moves side boxes, not arrowheads or pills). Measured with `capt.py`, seen in the pictures:
- artemisinin, anchoring on (the kit's default): the arrowheads into NADP+ (R5) and diphosphate (R2) are covered. NADP+ then looks like H+, which goes in. OQ-50 alone and the train show both arrowheads.
- irinotecan, consolidation on: the "or" between CYP3A5 and CYP3A4 on R3 is covered, so the picture no longer says they are alternatives. R1 shows its "or".
- irinotecan, off: on R3 the caption itself is half under the CYP3A5 box, because two captions are stacked.

The tooltips and the SBML stay right. OQ-50 alone already covers two arrowheads in urea (R1, R3, "x2 in data").
Fix: put the caption where no arrowhead, pill or box is, or move the side slot far enough that the arrowhead shows; add the overlap to selfcheck.
Do this before consolidation is switched on. The OQ-76 kits I could read (`oq76-k`, `oq76-kn-artemisinin`, `oq76-kn-urea`) still have it.

**[should-fix] S2. One regulator is written twice on one step.** `sbml.py`, `_regulator_mods`: the key is the species id, not the entity.
urea_cycle, both modes: N-acetylglutamate stands on the CPS1 steps as two modifiers, `s_.._mitochondrial_matrix_hepatocyte` and `s_.._mitochondrial_matrix`. The step in the hepatocyte also gets the copy from the other matrix.
The sign, molecule and step are right, so nothing is stated wrongly, but the docstring promises one modifier and the drawing shows one link.
Neither parent has it: it needs OQ-50's single CPS1 together with the train's reading of "allosteric activation".
Fix: key on the entity, prefer the species in the step's place.

**[should-fix] S3. `place_is_default` and the place basis can contradict each other** (constructed payloads, `probe1.py`).
A marked default state with a stated cell type is captioned "place not stated in the paper (default)" while the SBML says basis `stated`. A marked default state whose steps get a shared place, or that is unused, gives a false selfcheck failure.
No deterministic stage builds such a state; only an LLM audit patch could. On the one saved payload that has the marker the merged tree is clean in 3 styles, where the train fails.
Fix: do not carry the mark when the state has a stated place or no place.

**[should-fix] S4. A default copy can hide a stated "cell"** (constructed, consolidation on only). If the default copy comes first, the merged step stays in the default state and both outputs say "location not stated", although the other copy states the whole cell.
Fix: on a merge keep the state that is stated.

**[nit] N1.** The comment in `_Places.key` ("the key the registry gave before OQ-50") is exact only for "cell"; a marked default "cytoplasm" changes key too.
**[nit] N2.** `_ref_of` resolves without the actor's hint. A name that is both a protein and a complex could lose its label. Not reproduced.

## 6. Seen, not caused by the merge

- With consolidation on the SBML of urea_cycle (2 errors) and irinotecan (4) is invalid (libSBML 10404, a second `annotation` from `_mark_alternative`). Same counts on the train. Already owned by OQ-42 round 7; must land before the switch goes on.
- Negated and passive links are drawn with the plain arrow (OQ-74).
- coenzyme-a: 8 selfcheck errors for a one-protein complex (OQ-60). urea: one line runs through "arginine" in the spine style; the worker's record names it on both parents.

## 7. Not checked

- Anything at `e921a18b` beyond the merge hunks named above.
- No test was run by me. I did not look at pictures of the bands, cell and spine files, of the other seven payloads, or of the parents except artemisinin.
- The three source copies had no `data/enrichment_cache.json` and no database connection, the same for all three trees.
- My first stages-off job failed on all payloads because my copies lacked `reference/`; it was rerun as `OQ50m4-rv6off2`. The stages-on job ran after the fix.

Rule slips: one `sed -i` on my own scratch script, and one `python -I -c pass` that did nothing. No repository file was touched.


# Delta `5460a21c`..`1e162080`

VERDICT: APPROVE. No blocking point.

Scope: where F2 and OQ-12b meet OQ-50, and `dff86953`. Read the code; small direct probes on the tree (`probe1`, `4`, `7` to `10`, `lab12.py` in the same scratch folder). No queued run.

- `species_el`, `_no_id`, `no_id_el`: correct. A name a row lists as a synonym takes that row's answer, and used and unused entities follow one rule.
- `comp_names` in `selfcheck.py`: correct. It also removes the false failures A and C of S3 (unused default state, shared place). S3 case D (default mark with a stated cell type) is still open; constructed only.
- Placeholder species: OQ-50's identity rules read no species of a complex, so the strip cannot split or join one. In the probe it changes no entity, name or step; the lookup field does not reach the drawing or the SBML.
- Default-place captions: a default state named like a drawn place is put there as `inferred` in both outputs. In the five name cases tried, the drawing and the SBML agree.
- `dff86953`: the rewritten S4 test is stronger (three styles, two ways to break the label). The new check fires when only the visible label is removed, because no tooltip carries the text. No false alarm on saved drawings of the kits: 252 views, 96 with that box.

Nit: with several placeholder complexes `placeholder_species_removed` lists "Arabidopsis thaliana" once per complex.
Counts read in the worker's logs, not run by me: 1776 + 306 + 137 + 91 passed; equivalence 8, 14, 21, 8 passed, so the eight old failures are gone; S4 file 4 passed.
Still open from above: S1, S2, S4 and S3 case D. The TR3 kits had no output yet when I looked.
Rule slip: one more `sed -i` on my own scratch script.
