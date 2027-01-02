# Review of job 433 (two location rules). Reviewer verdict

Branches: shared slim/fetch-j433 (d9d30757, 8d0e9bc1 on 0b782392), A slim/fetch-j433a (f0ed05be), B slim/fetch-j433b (ce496235).
Nothing merges in this job. Read only: code read from `git archive` exports in C:/t/slimfetch/j433rev/{loop,sh,A,B}; every script run
through bounded_run.py, 0 survivors each time. No model call, no web or KEGG request.

## Verdict
- **Shared commit: APPROVE as the base for either candidate.** One rule in out/where.py, used by sbml.py, drawing.py (through render.py)
  and describe.py. SBML byte-identical to slim/loop in 120 of 120 rows (coder); I confirmed one row by my own rewrite with both trees.
- **A: APPROVE as a correct candidate, not supported by the counts.** The code does what the brief says. It fails mark 6 by 0.48 to 0.56
  in every run, and its pieces fall mostly because molecules lose their place and meet in one "not stated" pool.
- **B: APPROVE WITH CONDITIONS as a candidate.** The code does what the brief says and passes all six marks. But B's rule, as the brief
  wrote it, writes a molecule in a place that the step's own enzyme record names otherwise in about 9, 11, 5, 5 link pairs
  (b1, b2, w1, w2), and some of B's joins rest only on those. Condition before any merge: do not point a molecule of a step whose
  recorded_places name places when none of them is the pointed place (or its organelle). This is a general rule, a few lines in
  where.py. It may cost some of B's joins (see finding 1). No pass mark changes from my findings.

## Findings

1. **B points molecules against the step's own enzyme record (condition for B; no pass mark changes).**
   where.py B `rule()`: it points from what other steps have and never reads the step's own `recorded_places`. Script
   check6.py, over B's pointed link molecules of unplaced solid core steps (job 433 link rule):
   b1 62 pairs: 18 agree with a record of the step, 27 have no record, 17 name another place, 9 of them a specific one (the rest say
   only "Membrane"). b2 60: 15 / 31 / 14, 11 specific. w1 39: 15 / 9 / 15, about 5 specific. w2 42: 11 / 15 / 16, about 5 specific.
   What-if (whatif.py: undo only those pointers, same cut rule): b1 509 goes from 4 back to 5 pieces, b2 412 from 3 to 4, b1 502 from 1 to 3,
   w1 527 from 7 to 10. So in these rows B joins only because of a place the record contradicts. (The classifier is rough: generic
   "Membrane" records were not counted as a contradiction.)
2. **The shared commit changes 6 of 120 drawings (note; does not change the verdict).** My drawnodes.py dumped to_drawing_model for every
   row with slim/loop and with the shared tree. With each participant's own key taken out, the models are byte-identical in 120 of 120
   rows. Participant keys differ from the step's key in 6 rows: b1 504 (1), b2 504 (1), w1 526 (3), w1 535 (1), w2 526 (6), w2 535 (1).
   Those are exactly the 6 rows whose pathway.svg differs between out/base and out/today (cmp; overview.svg and SBML identical in all).
   render.py only reads the new key through pk(). So each difference is the PART_OF fold and nothing else. It breaks the letter of
   "behaviour today must not change" for the drawing, but it fixes a slim/loop mismatch: b1 504 and b2 504 step r7 has c14 in plastid in
   the SBML and in chloroplast_stroma in the loop drawing. Mark 4 needs that fix, so this does not matter for the verdict.
3. **A does not reach dashed steps in the drawing (note, A only).** where.py `cell()` returns `r.place` for steps outside `rx`, and
   drawing.py calls `where.of` for every shown step, dashed ones included. forms.py: in A, 316 dashed-step placements over the four runs
   (UniProt, GO, neighbour, Reactome) still draw their molecules in the step's place. A solid step with the same kind of place draws them in
   "not stated". No pass mark covers dashed steps. Fix if A is kept: apply the A test in `cell()` to every step.
4. **Crossing tie rule (note).** The coder breaks ties on the first key, and the brief leaves the choice open, so it is within the
   definition. Taking the last key instead gives b1 58 (not 59) and b2 53 (not 54) on the 29 counted rows; w1 and w2 do not change. Tied
   crossing steps: b1 6, b2 4, w2 clean 2, w2 repeat 1. B's pieces stay far below today's either way, so no pass mark changes.
5. **Small notes.** `Where.pieces(cut=...)` is used only by one test. `Where.pointed` sits in the shared class but only B fills it.
   apart.py, overview.py and route.py still import `shown` through sbml.py's re-export, which works. B's `seen` also reads neighbour-scope
   steps and transport ends. When a row has no solid step, describe counts pieces over its dashed steps (w1 and w2 542 say 4 pieces while
   the SBML has no reaction). That was already so before this job, and the page then says nothing is confirmed.

## Check items of REVIEW_JOB.md
1. **Diff vs the brief and the rules.** One shared module is used by the SBML, the drawing and describe. A and B each change only
   where.py `rule()`, plus B's one SBML note line in sbml.py. No id, name, EC or row in code or tests; A matches the place_from strings by
   prefix and suffix only. Largest changed files: describe.py 392, drawing.py 387, sbml.py 305/305/308, where.py 83/86/95 lines; render.py
   is vendor, which is exempt. vendor/__init__.py changed because RULES.md line 31 says each vendor edit is noted there. No environment
   read, no t2pw import, no mocks. test_j433.py builds literal Pathways and calls pure functions.
   Lines (t2pw_slim / tests): shared +119 -49 / +46 -0; A +5 -2 / +19 -0; B +17 -2 / +26 -4.
2. **Today unchanged.** See finding 2: 6 of 120 drawings change, each by the fold alone. The SBML is unchanged in 120 of 120 rows.
   out/base is the slim/loop rewrite and out/today is the shared commit's: my rw1.py rewrite of w1 526 with each exported tree matches
   them byte for byte (svg, sbml, description, overview).
3. **Rule A.** It keeps a place when place_from starts with "Reactome " or "Plant Reactome " and does not end in "(the enzyme's place)", or
   when there is no place_from and place_inferred is False. forms.py over the four runs: it keeps Reactome (36), Plant Reactome (14) and
   paper places (32). It drops "the steps next to it" (236), UniProt (131), UniProt GO (56), the UniProt EC-entry form (many),
   "the one step next to it" (1) and Plant Reactome "(the enzyme's place)" (1). This matches the brief, by general form.
4. **Rule B.** Pointing uses the places of placed steps and transport ends, after home(), computed with `at` from the steps' own places.
   A molecule is pointed only when it has exactly one place. Pointing cannot change any home() result, because a pointed place is already
   home()d. The crossing count is done as the brief defines it. The tie rule is in finding 4.
5. **My recount,** from pathway.sbml through libsbml (species mapped back to molecule and compartment), the link rule of _Text, core solid
   non-idle steps, solid non-neighbour transports, in count.py. It matches the coder's per-row files in 354 of 354 rows (plain pieces, cut
   pieces, placed pairs, pairs, page joined but split). Chosen rows, as plain / cut pieces, link pairs placed, page pieces:

| row | slim/loop | today | A | B |
|---|---|---|---|---|
| w1 534 | 2/2, 8/8, page 1 | 2/2, 8/8, 2 | 1/1, 0/8, 1 | 2/2, 8/8, 2 |
| w1 531 | 3/3, 4/21, page 1 | 3/3, 4/21, 3 | 1/1, 0/21, 1 | 1/1, 6/21, 1 |
| b1 403 | 6/6, 83/113, page 1 | 6/6, 83/113, 6 | 4/4, 37/113, 4 | 2/2, 92/113, 2 |
| b1 509 (B points) | 5/5, 17/21, page 1 | 5/5, 17/21, 5 | 1/1, 0/21, 1 | 4/4, 19/21, 4 |
| b2 412 (B points) | 4/4, 6/23, page 2 | 4/4, 6/23, 4 | 2/2, 0/23, 2 | 3/3, 9/23, 3 |

   SBML vs drawing (drawnodes.py, per solid core step: the link (molecule, place) species in the SBML vs the renderer's participant nodes
   from render.build): 0 of 1220 steps differ in today, A and B. In slim/loop 2 differ (finding 2). The page's pieces equal my SBML count
   in every row that has a solid step, in today, A and B.

   Run totals (coder's basis: 29 rows in b1 and b2, row 401 left out): they match tables.md exactly. Today / A / B cut pieces:
   b1 95/51/59, b2 88/44/54, w1 clean 54/37/38, w1 repeat 36/17/24, w2 clean 56/36/39, w2 repeat 36/17/23. Crossings in B:
   4, 3, 0, 1, 1, 1. Link pairs with a place, today / A / B: b1 497/82/559 of 778; b2 506/70/566 of 779; w1 clean 228/10/251 of 456;
   w1 repeat 93/10/109 of 154; w2 clean 262/10/286 of 460; w2 repeat 90/10/108 of 147. SBML reactions lost / gained: 0 / 0 in every run
   and version. libsbml read errors: 0. done.txt failures: 0. One difference: w2 repeat solid core steps are 65 by my count and 64 in
   tables.md, because w2 529 has one idle step (a matter of definition).
6. **Five B pointers not in the coder's example** (the coder named only one mitochondrion case, in b1 403, which I avoided):
   - b1 509 r7: CBGA is written in plastid. The step's UniProt records say Secreted and apoplast. It **contradicts** the record.
   - b1 412 r1: quercetin is written in er_membrane. The step's GO record says cytoplasm. It **contradicts** the record.
   - b1 502 r10: sinapate and sinapoyl-CoA are written in cytosol. The step's UniProt records say ER and peroxisome. It **contradicts** the record.
   - b1 501 r44: 3-hydroxy-OPC8-CoA is written in peroxisome. The step's UniProt records are mostly peroxisome. It **agrees**.
   - b1 523 r26: sulfide and O-acetyl-L-serine are written in cytosol. The step's GO records say cytoplasm and cytosol. It **agrees**.
   (Also w1 527 r29: homomethionine is written in er_membrane, while the records say cytosol, mitochondrion and plastid. It contradicts.)
7. **Unit tests.** On the B export: 818 passed and 1 failed. The failure (test_lookups short-symbol) fails on the slim/loop export as well,
   because a data file git does not track is missing from the export. So B agrees with the coder's 819. I accepted the coder's counts for
   shared (816) and A (818).

## Steps gained and lost
None. No solid step and no SBML reaction leaves or enters in A or B (by step id and by SBML reaction id), so no step needs a label. The
changes are to where molecules are written, judged in finding 1 and item 6.

## What the report left out
- The drawing change of the shared commit: 6 rows, the fold only (the report says "not counted").
- slim/loop's own SBML-vs-drawing mismatch in 504, which the shared commit fixes.
- Any check of B's pointers against the step's own enzyme records. "Each has a source step" is true by how B is built.
- A's rule does not reach dashed steps in the drawing.
- How much the tie rule changes the counts (1 piece in b1 and b2).

## Not checked
The saved PNG and SVG drawings by eye. The biology of the pointers beyond the recorded places in pathway.json (no web). Unit tests on the
shared and A trees. The causes-of-breaks table (job 432's method), which I did not recount. Hold rows are not involved.

## For the product owner
Should B point a molecule at all when the step's own enzyme record names a different place? And is a molecule place that the paper
does not state, inferred from other steps, acceptable in the SBML if it carries a note?

Scripts and logs: C:/t/slimfetch/j433rev/{count,detail,drawnodes,rw1,check6,forms,whatif,cmp}.py, logs/, recount.json.
