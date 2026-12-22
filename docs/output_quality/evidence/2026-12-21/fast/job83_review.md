# Job 83 review: APPROVE WITH CONDITIONS (C1 to C4, all small)

Branch slim/fetch-j83 (25c5fe23, 72901207) on d28f029f. Merges into c2248908 with no conflict.
`tests/unit`: 374 passed on the branch, 381 on the merged tree, 0 survivors both times.
Lines: `t2pw_slim/` +88 -42, `tests/` +44 -1. drawing.py 338 lines, sbml.py 281. No name or id added, no mocks, no `t2pw` import.
Checked: all 106 non-hold rows for SBML and payload; the coder's 106 SVGs read by my own script; three rows rendered for real before and after.

## Conditions
**C1 (high). 39 solid steps known only from Rhea still have no source.** `drawing.py:207` and `sbml.py:225,263` look only at SOURCES (KEGG,
Reactome, Plant Reactome, PlantCyc). 39 solid steps in 20 rows, and 51 possible ones, have Rhea and no paper. Hover says no source; the
SBML note names none in 39 of 39. Examples: pb36/3 r43, pb36/34 r14, s_phytanic r2.
RESULT.md says this kind is 0: `compare.py` skips every step with Rhea (`"Rhea" not in db`). Correct the table.
Fix: use `(*SOURCES, "Rhea")` in those three places. Rhea is never the first record of a solid KEGG, Reactome or PlantCyc step, so no label flips.

**C2 (medium). A step left out of the picture is not mentioned anywhere.** 7 steps are in neither output; 4 are solid. No compound is lost, but
three proteins are now in no output: the UDP-galactose 4-epimerase (s_galactose r3), Taz1 (fresh24/223 r19) and the NACT transporter
(dev24/103 r1). All three are real steps written badly. In fresh24/217 the numbers jump from R8 to R10 with no word.
Leaving them out is right, saying nothing is not. Fix in `draw()`: list `not shown(r) and not r.summary_of` in one sentence, add it to `cap`
and to `problems` (it then reaches notes.md). Append it after the DRAW_MAX line, because `problems[0]` gets the style text.

**C3 (medium). 107 regulations are missing from the SBML and the picture says they were exported.** The legend footer counts 171 regulation links
as "exported" (42 rows). In the SBML 14 are modifiers, 50 are notes and 107 are nowhere (`sbml.py:153` files them under a protein id nobody reads).
Fix: put those 107 in the model note, one line each ("Regulation: X inhibits Y; Y works in no written step"), and delete the
"exported, withheld" words at `vendor/diagram/render.py:3821-3822`.

**C4 (medium). Reword the legend in the renderer, not by replace.** If the renderer's sentence changes, `replace` does nothing at run time; only
`test_drawing_post.py:45` would notice. RULES.md allows vendor edits. Edit `render.py:3723`, note it in `vendor/__init__.py`, and delete
`drawing.py:20-21` and the `.replace` at 324. The new text is also not true for all: 41 drawn dashed steps are model proposals with no database.
Suggested: "possible step: unclear, unconfirmed, or not in the paper". Change `render.py:3747` too: "inferred: no transport stated in the
paper" shows in 6 rows, and in all 6 the transport has a paper quote.

## Answers
1. No distinct conversion lost: s_galactose r66 and fresh24/217 r12 hold the same change. No step has an empty side in these rows. Transports are not
   touched by the rule. dev24/107 R13 (nitrite and H+ to nitrite) is still in both outputs; it comes from `checks/rhea.py` and needs its own ERRORS row.
2. All 14 new modifiers read with their quotes: right step and right sign, 14 of 14. For 3 of them the protein also works in a possible step,
   which SBML leaves out anyway. No modifier is written twice on a step. None of the 107 targets sits in a complex that does work.
3. "The paper states it" now needs paper evidence: right. "Not stated in the paper" on a quoted step: 11 before, 0 after. Abstract-only title: right
   on all 40 rows. Rhea only and model only: see C1 and C4.
4. See C4.
5. Units are sound: concentration reads as mole per litre, compartments as litre. libsbml with all checks on: 6962 warnings before, 0 after;
   0 errors both. Reactions 2121 both; modifiers 2978 to 2992.
6. Can go: the two POSSIBLE constants, their comment and the replace (C4), and the exported/withheld words (C3).

## Low, no action needed now
- A regulation aimed at a transport would be in SBML and not in the drawing (`drawing.py:163`). None in 106 rows.
- 9 or 10 KEGG steps that gained a paper quote no longer name KEGG in the hover; the SBML note still does.
- The wider canvas works: in s_plastoquinol two cut-off side molecules are now whole.

Found and extra: `pathway.json` is untouched, so both are unchanged; I did not rescore. Product owner: nothing to decide.
