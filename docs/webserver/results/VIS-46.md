# VIS-46: no page-size glyphs for compartments in the SBML Layout

Branch `vis/vis46-empty-comp-glyphs-1205`, base ca2df65c. Code commits 59cd77e4 (writer + unit tests) and 3b9837f5 (contract test).

## Root cause
`sbml_layout.py` gave a compartment with no drawn box, no member glyphs and no child boxes a glyph the size of the whole canvas
(VIS-37 review nit 3). On urea_cycle, `c_cell` and `c_mitochondrial_matrix_hepatic_stellate_ce` were page-size rectangles at 0,0 in both layouts.

## Rule implemented
1. A compartment with a drawn box keeps it, unchanged.
2. Otherwise, with members or child compartment boxes: the bounding box of its species glyphs and its child boxes plus `PAD` (12), children first
   (new helper `_auto_boxes`; a parent cycle falls back to the remaining ids).
3. Otherwise: no glyph (valid Layout). The `canvas` stat key is gone. Render styles list only emitted glyph ids, so none dangles.

## Files
- `src/t2pw/clean_model/export/sbml_layout.py`: `_auto_boxes`, the canvas fallback removed, docstring.
- `tests/test_sbml_layout.py`: two new unit tests (member box + padding, parents wrap children, empty compartment has no glyph, drawn box untouched) and one rewritten test (below).
- `sbml.py`, `render.py`, the drawing model: untouched.

## Numbers (vis46-p1 on 59cd77e4, src unchanged since; evidence `changes.md`)
- `FILES_TOTAL=77` files compared (13 pathways, six formats; one file fewer than 13 x 6): non-SBML changed = none; SBML model part (listOfLayouts stripped) changed = none (13/13 identical).
- libsbml with package checks: 0 errors, 503 warnings (same class as before).
- Compartment glyphs 86: 70 drawn, 16 auto, 0 page-size, 0 glyph problems (every auto glyph encloses its direct members). 3 auto glyphs have no direct members (they wrap children).
- 60 of 141 compartments have no glyph (empty, undrawn).
- Tests vis46-t2 on 3b9837f5: 140 passed, 1 skipped, 0 survivors.

## SBMLNetwork render (0.5.12), checked by eye
- `urea_cycle.png`: no page-size box. The large grey box is `c_liver` (wraps hepatocyte, macrophage, hepatic stellate cell), 18,38 4366.7x1538 on a 4418.7x1752 canvas; byte-identical to base, which already sized it from its children.
- `biotin.png`: no page-size box. The grey box is the cell, with two small faint boxes behind the glycogen glyphs, as before.

## Existing-test edit (a contract change, not a weakening)
`test_every_species_reaction_and_compartment_has_a_glyph_and_none_dangles` asserted that every compartment has a glyph. That contract is
replaced on purpose by the rule above. It is now `test_every_species_and_reaction_has_a_glyph_and_only_empty_compartments_go_without`:
species and reaction glyph ids equal their SBML ids; every compartment glyph points at a real compartment; every compartment holding a species
has a glyph; a compartment without a glyph holds no species.
The manager's clause "a compartment containing a child compartment that has a glyph has a glyph" is NOT asserted on the SBML: the served SBML has no
parent link to read. It is covered only by the `_auto_boxes` unit test (parent wraps child).

## Dead ends
The first focused run (59cd77e4) failed 1 test, the old all-compartments-have-a-glyph equality, exactly as expected; fixed in 3b9837f5.

## Open questions
None.
