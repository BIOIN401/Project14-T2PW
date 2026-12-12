# OQ-50 review 4 (fresh, independent)

```
VERDICT: CHANGES
Reviewed: oq/OQ-50-one-model 8d4bc9b7..f542b76d (code be5e703f; OQ-12 carried by 4e3f98db)
```

Three bounded fixes: two small ones in `drawing_model.py`, one for covered captions. The one-model design is right and stays.
The coordinator's five rulings are taken as given and not raised.

## Findings

**[blocking] B1. `src/t2pw/vision/drawing_model.py:935-944` (`_ends`, neither end drawn yet): a place the paper states is written as "location not stated".**
`alone()` (line 914) gives an undrawn end its own stated place, but it is called only when exactly one end is undrawn. With both undrawn, the code
tests one shared place, then the pathway place, then returns not stated for both. This contradicts the method's own docstring.
Failure scenario: chlorophyll interactions 22 (GUN1 -> ABI4) and 23 (ABI4 -> PhANGs) name no state. The payload states GUN1 in the plastid
("A plastidic pentatricopeptide repeat protein, GUN1") and ABI4 in the nucleus. Head gives `s_49_location_not_stated` and `s_26_location_not_stated`,
each with the note "Location not stated for this species"; the drawing says the same. (Integration drew GUN1 in the plastid, so that one is a step back.)
It also depends on the partner: with a drawn partner the same end would get its stated place.
Fix: after the shared-place test, return `alone(a), alone(b)`. That already gives own stated place, then pathway, then not stated.
Test: both ends undrawn with two different stated places; control with none stated. No present test covers this.

**[blocking] B2. `src/t2pw/vision/drawing_model.py:861-864` (`_transports`, from-side rule): coenzyme-a ECF transporter complex and TcyJKLMN are put in "extracellular" although the payload locates their members in the plasma membrane.**
`protein_locations` has EcfT, TcyJ, TcyK, TcyL, TcyM and TcyN, all in "Bacillus subtilis plasma membrane", stated. They are the complexes' listed components
(`['EcfT']`, `['TcyJ'..'TcyN']`). `_known_places` (644) copies a member's place only for `one_protein` wrappers, so the rule sees nothing and takes the cargo's from-side.
Failure scenario: SBML t_1 and t_2 have their transporter species in the compartment "extracellular"; the delivered drawing prints "extracellular" under both.
The written reason "is located nowhere else" and RESULT line 315 ("None of the three is located anywhere in the payload") are false for these two.
Fix, in `_transports` only: a transporter that is a complex with no known place takes the one place all its located members share (basis `inferred`,
reason names the members); otherwise the from-side rule as now. Correct RESULT line 315. Test with a multi-member complex, plus a control whose members differ.

**[blocking] B3. The acceptance condition "no covered caption or badge" does not hold on two delivered (auto) drawings.**
1. sour-taste `auto.svg` (head9i): the OTOP1 box covers the top of the "cell boundary" label (about half hidden in the PNG) and T1's catalysis line runs through it.
   Integration's delivered drawing has neither; the auto style changed from bands to cell.
   Related, same node: OTOP1 of T1 and T3 is drawn inside the "Type III cells" box while its own `data-comp` and the SBML say "location not stated",
   so the picture and the file disagree. `drawing_vs_sbml` cannot see it (transporters compare as "*", `output_checks.py:582`).
   The payload's two places, "apical" and "apical membrane", are both in Type III cells.
   Fix: keep the boundary label clear of node boxes (`render.py`). Then either give the transporter the nearest place common to all its candidates
   (here Type III cells, basis inferred, both candidates in the reason), or do not draw a not-stated transporter inside a named cell.
2. ent-item6 `auto.svg` (head9i): the tag "same as I4" lies 25 % under "same as I2" and reads as half hidden; "same as I3" is 5 % under the promoters box. Integration: 0.
   Cause: two links now end on the one EntB node. Fix: offset the tag when its slot is taken (the `x2 in data` badge already does this).
Not new: enterobactin "same as I5" 57 % -> 38 % and lipid-a "same as I6" 38 % -> 31 % were covered on integration and improved; the same tag fix should clear them.
If the coordinator accepts these tags as they are, that is a ruling to write down; I cannot confirm the condition.

**[should-fix] S1. `drawing_model.py:587` (`_place_notes`): a known place the paper states, but not drawn, gets no note; a weaker database one does.**
irinotecan CYP3A4 (stated: liver) sits in "location not stated" with no word of the liver in its tooltip or species note, while artemisinin ADH1 shows
"known place: cytosol (from database)". Only `unusedEntities/@unusedIn` keeps it. Add the note without "(from database)".
`test_a_stated_known_place_is_not_called_from_database` fixes the absence and would need to change; its name still holds.

**[should-fix] S2. `output_checks.py:1409-1453` (`transporter_places`) cannot catch B2 or B3.**
It skips a transporter with no row of its own (members are not read), one with several places, and one whose SBML species has another name; and it accepts any
substring (`want not in got and got not in want`). "0 on 14" therefore covers only transporters with exactly one place. Add the member case with the B2 fix.

**[nit] N1.** sour-taste spine, `labels_truncated` 0 -> 2: "location not stat... -> cytosol". The longer place name is cut. Readable from context; not the delivered style.
**[nit] N2.** The drawing does not show that a transporter's place is inferred (the SBML does). It matters for the from-side cases (Lpt system, CERT). Check after the merge with OQ-60.

## The four questions

**(a) Transporter places.** ECF and TcyJKLMN -> extracellular: wrong, see B2. The only place on the complexes themselves is the gap resolver's unsupported default, so
leaving integration's "cytoplasm" was right; the replacement is not. Lpt system -> periplasmic leaflet: acceptable; neither it nor any member is located, the from-side is
the rule, and the SBML says `inferred`. CERT -> ER: same, acceptable. MsbA, CoaX, TonB and TolC now sit where the payload puts them (review 3 B1 fixed).

**(b) Crossings per style.** Beyond the accepted headline: urea spine 38 -> 71, irinotecan spine 7 -> 17, irinotecan_live bands 1 -> 16, cell 1 -> 19, spine 2 -> 12,
lipid-a cell 18 -> 25, sour-taste bands 0 -> 1. Same causes as the accepted ones (corrected places, one node per entity per place). Urea spine is dense but has no box
overlap and is not delivered. The irinotecan, irinotecan_live, lipid-a and urea auto drawings are readable at normal scale. Over 14 pathways x 4 styles: no box on box; a line
through a box only in artemisinin auto/bands (H+ stub grazes a pill corner, the same on integration). Lines still pass through transport captions in coenzyme-a (T2, T3; 2 -> 2) and
irinotecan_live (T3); the new halo keeps them readable. So the condition holds in substance except for B3.

**(c) Chlorophyll, 40 new species, 21 nucleus.** Not invention. All 21 are ends of interaction rows whose own `biological_state` is "nucleus", with a paper quote and no
estimate marker; GluTR1 (plastid) and CHL27, CHLD, CHLI2 (thylakoid membrane) likewise. GUN1 and ABI4 are the opposite fault (B1).

**(d) Invariants.** See below; all hold.

## Checked and found sound

- Model against `served.sbml`, own script, 14 pathways: every compartment has a payload word; each reaction's participants share one compartment; no empty compartment, no
  unused species, no duplicate (name, place); every transporter's SBML place and basis equal the model's. Nothing withheld.
- Ids of folded and merged rows are kept in the SBML.
- Kits at f542b76d: `drawing_vs_sbml` 0 on 14, `transporter_place` 0 on 14, errors head <= integration on 14 (sour-taste 2 -> 2, all others fall).
- Biology code: `git diff 4e3f98db..HEAD` touches nothing under pipeline/, pwml/, mapping/, rag/, curation/ or llm/prompts/; the curation and `pwml/ir.py` changes come from OQ-12.
- Golden-seam files are not in the diff. Edited tests are listed in RESULT with reasons, including the SVG hash pin (one `.xcap` halo line).
- Earlier findings: review 2 N1, N2, N4, N5 fixed; review 3 B1 (except OTOP1, B3), S1 (limits in S2), S2, S3, S4 and N1-N4 fixed; N5 is an open question in RESULT.
- Test logs of f542b76d, read, not run by me. `OQ-50-f8`: touch 1062, oq50 22, oq 434, vis 149, clean-model 101, vision 456, golden seam 2 / 8 / 4 / 24, all passed, 0 survivors;
  equivalence 1 + 5 + 2 failed. Those 8 failing test names are the same 8 as in the base log `OQ-50-eqb2`. The 6 errors in the touch batch are the default-path file sharing one process.
  `OQ-50-s6`: SMOKE 511 passed.

## Not checked

- I ran no pytest (by the brief). The "red without the fix" claims rest on the recorded red logs and on reading.
- `OQ-50-s6` was still running its last equivalence step when I finished.
- The merge with current `oq/integration` (df666139): the kits compare with edd859a2.
- No browser check; PNGs and SVG geometry only. Coverage percentages use estimated text widths.
- I did not try the proposed fixes; after them rerun the sour-taste, ent-item6, coenzyme-a and chlorophyll kits first.
