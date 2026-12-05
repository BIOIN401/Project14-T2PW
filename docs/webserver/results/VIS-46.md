# VIS-46: no page-size glyphs for compartments in the SBML Layout

Branch `vis/vis46-empty-comp-glyphs-1205`, base ca2df65c. Code commits 59cd77e4 (writer + unit tests), 3b9837f5 (contract test),
e65c331c (review F1/F2 fix). Final code HEAD for the proofs and tests below: ea2119b3.

## Root cause
`sbml_layout.py` gave a compartment with no drawn box, no member glyphs and no child boxes a glyph the size of the whole canvas
(VIS-37 review nit 3). On urea_cycle, `c_cell` and `c_mitochondrial_matrix_hepatic_stellate_ce` were page-size rectangles at 0,0 in both layouts.

## Rule implemented
1. A compartment with a drawn box keeps it, unchanged.
2. Otherwise, with members or child compartment boxes: the bounding box of its member glyphs and its child boxes plus `PAD` (12), children first
   (new helper `_auto_boxes`; a parent cycle falls back to the remaining ids). Members are the species glyphs, keyed by each species' own SBML
   compartment (`species@compartment`), not by the drawing node's compartment (review F1).
3. Otherwise (truly empty): no glyph (valid Layout). The `canvas` stat key is gone. Render styles list only emitted glyph ids, so none dangles.

## Files
- `src/t2pw/clean_model/export/sbml_layout.py`: `_auto_boxes`, members from species glyphs, the canvas fallback removed, docstring.
- `tests/test_sbml_layout.py`: new unit tests (member box + padding, parents wrap children, empty compartment has no glyph, drawn box untouched,
  an unplaced node's compartment gets a glyph around its species glyph) and one rewritten test (below).
- `sbml.py`, `render.py`, the drawing model: untouched.

## Numbers (vis46-p2 on ea2119b3; log `C:/t/vis-runs/logs/sm-r2/vis46-p2.log`, evidence `changes.md`)
- `FILES_TOTAL=77` files compared (13 pathways, six formats; one file fewer than 13 x 6): `NON_SBML_CHANGED` none; `SBML_MODEL_PART_CHANGED` none
  (model part outside `layout:listOfLayouts` identical on 13/13). Only Layout content changes, as intended.
- libsbml with package checks: `LIBSBML_ERRORS=0`, `LIBSBML_WARNINGS=503` (the same as base).
- Compartment glyphs: `COMP_GLYPHS=105` (drawn 70, auto 35), `COMP_GLYPHS_PAGESIZE=0`, `COMP_AUTO_WITHOUT_DIRECT_MEMBERS=3` (they wrap children).
- `COMPARTMENTS_WITHOUT_GLYPH=41 of 141` (truly empty, undrawn).
- `EMPTY_BUT_HOLDS_SPECIES=0` (no compartment without a glyph holds a species that has a glyph, per file and per layout), `GLYPH_PROBLEMS=0`.
  Strip species (below the canvas, not a drawn position) have glyphs, so they are counted too and none is left in an unglyphed compartment.
- Focused tests vis46-t3 on ea2119b3: 141 passed, 1 skipped, 0 survivors.

## SBMLNetwork render (0.5.12), re-rendered on ea2119b3 and checked by eye
- `urea_cycle.png`: no page-size box. The large grey box is `c_liver` (wraps hepatocyte, macrophage, hepatic stellate cell), 18,38 4366.7x1538 on a
  4418.7x1752 canvas; byte-identical to base, which already sized it from its children.
- `biotin.png`: no page-size box. The grey box is the cell, with two small faint boxes behind the glycogen glyphs, as before.

## Existing-test edit (a contract change, not a weakening)
`test_every_species_reaction_and_compartment_has_a_glyph_and_none_dangles` asserted that every compartment has a glyph. That contract is
replaced on purpose by the rule above. It is now `test_every_species_and_reaction_has_a_glyph_and_only_empty_compartments_go_without`:
species and reaction glyph ids equal their SBML ids; every compartment glyph points at a real compartment; every compartment holding a species
has a glyph. The duplicate assertion is dropped. "A compartment without a glyph holds no species" is checked on all 13 pathways by the proof
script (`EMPTY_BUT_HOLDS_SPECIES=0`), not in the fixture test.
The clause "a compartment containing a child compartment that has a glyph has a glyph" is NOT asserted on the SBML: the served SBML has no
parent link to read. It is covered only by the `_auto_boxes` unit test (parent wraps child).

## Dead ends
- The first focused run (59cd77e4) failed 1 test, the old all-compartments-have-a-glyph equality, exactly as expected; fixed in 3b9837f5.
- Review 1: REJECT. F1 (blocking): membership came from the drawing node's compartment, so unplaced (spine-style) nodes left their SBML
  compartment holding drawn species with no glyph, in 6 of 13 files in both layouts (furochromone 26/26, artemisinin 25, irinotecan 17,
  ceramide 7, ent-item6 3, enterobactin 2). F2: no test covered it, and one assertion was duplicated. F3: this doc claimed "a compartment
  without a glyph holds no species" without proof. The first-version numbers (86 glyphs, 60 of 141 without) were wrong for that reason.
  Fix in e65c331c: members from the species glyphs by species SBML compartment, a stub-exporter test for the unplaced node, the duplicate
  dropped, and an `EMPTY_BUT_HOLDS_SPECIES` check in the proof script. The Layout of the affected files changes (the base's page-size glyphs become
  member boxes); the model part stays identical.

## Round-2 review: APPROVE WITH NOTES
Full review: `C:/t/vis-runs/scratch/sm-r2/review46/REVIEW.md`. The verdict also accepts the test edit as a contract change.
- N1: existing auto boxes also moved, because members are now the species glyphs by species compartment. irinotecan's `c_liver` went from height
  912 to 52 (1466 to 52 in the second layout); `c_gut_lumen` went from 525 to 522.
- N2: some member boxes overlap in artemisinin and irinotecan. The members' bounding-box rule makes this unavoidable.

## Open questions
None.
