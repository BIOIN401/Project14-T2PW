# Job 83: payload, SBML and drawing

Branch `slim/fetch-j83`, head c47341c5. Commits: 25c5fe23, 72901207, a25e42f6 (merge of c2248908), 71c9f378 (C1 to C4),
c47341c5 (Rhea guard, can be dropped on its own).
Against c2248908: `t2pw_slim/` +105 -49, `tests/` +80 -1. `tests/unit`: 384 passed, 0 survivors.

## Method
106 saved rows (pb36 26 non-hold, set32 32, fresh24 24, dev24 24). SBML and drawing made by the code from each saved `pathway.json`,
SBML read back with libsbml, drawing read from the SVG nodes and lines (`gen.py`, `compare.py`, `diffsteps.py`, `edge.py`, `mods.py`,
`idle.py`, `score13.py`). Most compare renders used one style and straight lines: same data, line geometry not meaningful there.
Real renders after the review: fresh24/220, s_choline, pb36/30, dev24/103. No `full.py` replay.

## Every step
3946 reactions and 120 transports. Present or absent, inputs, outputs, direction, amounts, enzymes, place, dashed: all agree
between payload, SBML and drawing, except the kinds below. SBML reactions 2011 before and after, transports 110.

| Mismatch | before (rows) | after | note |
|---|---|---|---|
| SBML note "the paper states it" with no paper evidence | 236 (37) | 0 | |
| Regulation in the drawing, nowhere in the SBML | 171 (42) | 0 | 14 modifiers, 50 notes on the protein, 107 lines in the model note |
| Database-only step with no database label: KEGG, Reactome, PlantCyc | 86 (19) | 0 | |
| Database-only step with no database label: Rhea | 39 solid, 51 possible | 0 | missed in my first table: the check skipped Rhea (review C1) |
| Step in neither output, said nowhere | 7 steps, 4 solid | 0 | named on the picture and in the notes (review C2) |
| Legend footer counts regulations as "exported" that are not | 42 rows | 0 | count removed (review C3) |
| Dashed legend says "the paper calls it unclear", step is database or model only | 53 rows | 0 | renderer text changed (review C4) |
| "No transport stated in the paper" on a quoted transport | 6 rows | 0 | renderer text changed |
| Molecule or protein drawn again for a regulation link | 29 (18) | 19 (13) | 10 transporter pills, 9 regulators drawn at their target's place |
| Box cut off at the right edge | 25 (9) | 0 | |
| Left-out notice counts summary steps | 14 (14) | 0 | |
| "Not stated in the paper" on a step with a paper quote | 10 (5) | 0 | |
| Regulation or lone node pointing at an undrawn step | 9 | 0 | |
| Step with the same compounds on both sides: drawn, not in SBML | 4 (4) | 0 | left out of both, and named |
| Tissue a step names drawn as "location not stated" | 6 steps (2) | 0 | |
| libsbml unit warnings | 6962 (106) | 0 | no libsbml errors before or after |
| Transport, one unstated place on both sides: A -> A in SBML, loop in picture | 28 (15) | 28 | kept, they agree |
| Two species with one name in one compartment | 1 | 1 | payload duplicate |

A possible transport's transporter line is solid, like any catalysis line. 6 regulations on possible steps follow the dashed and left-out rules.

## Changed steps, read by hand
Found and extra: the writers do not touch `pathway.json`, so they are unchanged. Not re-scored, except the row below.
Solid steps removed from the drawing, none added: s_galactose r3, fresh24/217 r9, fresh24/223 r19, dev24/103 r1. None changes a compound.
The review reads three of them as real steps written badly (their enzymes are now only in the notice).
Two dashed no-op steps also left the picture (pb36/23 r23, fresh24/223 r13).
14 new modifiers: the payload's regulation on the only step of its target. The reviewer read all 14 with their quotes.

## Rhea guard (new runs)
The H+ is added in `lookup/rhea.py` `apply()`, not in `checks/rhea.py` (which only flags; my first report named it wrongly).
Guard there: a step with the same compounds on both sides gets no added molecule. It changes one saved step: dev24/107 r13
(solid; nitrite + H+ -> nitrite becomes nitrite -> nitrite, so neither output shows it and the notice names it).
Scored with and without the H+: found 15 of 29, extra 36, same matches. No scored step is lost.

## The four pictures
- Small (fresh24/220): the route looks like four pieces, because chain molecules are drawn again in each place (job 82 changes places
  in new runs). R1 and R10 are the same conversion drawn twice (payload).
- Plant (s_choline): the cytosol steps R2 and R3 look like a separate route. An inhibitor lands on one of two boxes of the same enzyme.
- Bacterial (pb36/30): three "same place on both sides" loops read as transports that move nothing. shiA and cirA appear twice.
- Large (dev24/107, before the review): lines in the main block cannot be followed. R13 reads as a real step (saved payload).

## Open
- 107 regulations are on proteins that work in no written step: SBML has no place for them but the model note.
- A regulation aimed at a transport would be in SBML and not in the drawing (none in 106 rows). Transporter pills take no link.
- 9 or 10 KEGG steps that gained a paper quote no longer name KEGG in the hover (SBML note still does). PWML was not compared.
- pb36/5 (141 steps) takes about 15 minutes to draw, as in its saved run.

## Dead ends and slips
- Flagging transporter lines of possible transports as solid was my checker's error.
- First tissue fix drew each tissue label twice; seen in the picture and fixed.
- Three render calls hit their time bound, each with 0 survivors. Once a short script ran beside a render (two Python processes).

## ERRORS row (A64)
| A64 | SBML, drawing and their words differed from the payload around the steps | Each writer had its own rule for which steps, sources and regulations to show; left-out things were not said; the canvas ignored the boxes | Job 83: one `sbml.shown` rule, every database named as a source, left-out steps named, every regulation in the SBML (14 modifiers, 50 protein notes, 107 model-note lines for proteins with no step), true legend, Rhea adds nothing to a no-change step. Open: transporter pills take no regulation link, A -> A transports with no place, 9 or 10 hovers lost KEGG |
