# Review of job 432 (count only). Verdict: APPROVE

Reviewer files: `recount.py` + `recount.txt` (my six rows, from pathway.sbml), `check2.py`/`check2.txt` and `check3.py`/`check3.txt`
(all rows: neighbour transports, what-if C and C2). All run through bounded_run.py, 0 survivors each. Nothing in slim/, the runs or j432 was changed.

## What I expected before reading RESULT.md
- sbml >= mol by construction (the place graph only splits molecule nodes; a transport joins the same molecule), so the two layers
  (sbml - mol, mol - 1) cannot trade breaks whatever the cause order or membrane table.
- Risks: a wrong `home()` restatement; neighbour transports dropped; a file check that is not independent; a "currency" pass that joins
  anything; the page using a different step set from the count.

## 1. Script against the brief (count432.py)
- mol: `self.route.pieces()` on `_Route(t, core)`, core = `shown and _solid`. Same call as describe.py 258, except describe.py 340 uses
  `core or all_steps`: only row 542 (no solid step) differs, and RESULT.md reports it. Note only.
- home(): `make_home` (lines 70-77) matches sbml.py 166-171: same `at` (all non-dashed shown steps, neighbours too, and transport ends),
  same `moved`, same PART_OF test, `or NOWHERE` stands for sp()'s `place or NOWHERE`. Correct.
- Same step set and link rule in both counts: yes (`R.steps`, `_Text.link`).
- Solid transports join: only scope not neighbour (`txj`, line 93). The SBML also writes neighbour transports. Measured on every row of all four
  runs (check2.txt): sbml pieces with neighbour transports joining = same total in every run (95, 88, 90, 92). No effect.
- File check (lines 222-252) reads the written SBML and checks species id, compartment and side for each counted step. Its transport union
  (line 249-251) joins every reactant with every product, so it can only over-join; a mismatch would show as a disagreement, not hide one.
  30/30 and 29/29 agree. Note only.
- Causes: two layers as briefed, order (d) (b) (a) (c) and (e) (f) (h) (g), sums asserted per row (lines 267-268). The (h) pass (line 174)
  joins on all participants, water and H+ included, so it can take a break that is really (g). It is inside the molecule layer and (h) is
  at most 3 per run. Cannot move the answer.
- What-ifs A and B and the "supported" rule are as briefed. B never uses `cand[0]` (every table entry has two or more spaces). Fine.
- Script 288 lines, scratch only. The only literals are the brief's repeat rows and the membrane table the brief asked for.

## 2. My six rows (from pathway.sbml; json only for status, scope and link molecules), written before reading the main session's table
| run/row | page | mol | sbml | breaks and cause |
|---|---|---|---|---|
| w1 534 | joined | 1 | 2 | Calcidiol at er_membrane (r3, r10) and at mitochondrion (r4, r11), no transport: (c) two real places. Dashed t1, t2 do not carry it between the two. |
| w1 531 | joined | 1 | 3 | r5, r7 in er_membrane; their products go on in not_stated steps (r6, r8): two breaks, both (a) no place |
| w1 540 | joined | 1 | 1 | all cytosol, one chain |
| w2 553 | joined | 1 | 1 | all cytosol, one chain |
| w1 548 | split 2 | 2 | 2 | all not_stated; lactate piece and F420 piece; dashed r1 (L-lactate to 2-phospho-L-lactate) would join: (e) |
| w2 530 | split 2 | 2 | 3 | trans-Cinnamate at cytosol (r12) and not_stated (r13): (a). isoliquiritigenin/liquiritigenin piece: no step, solid or dashed, links it to the rest: (g) |
All six equal the script's csv (mol, sbml and each cause) and, read afterwards, the main session's table. Page "joined" iff mol = 1 in all six.

## 3. The answer
Place share of all breaks, by the fixed mark (more than half): b1 56/66 = 85%, b2 52/59 = 88%, w1 42/60 = 70% (clean 21/31 = 68%,
repeats 21/29 = 72%), w2 45/62 = 73% (clean 23/33 = 70%, repeats 22/29 = 76%). Holds in every run and subgroup.
Can anything cross the line? Cause order and the membrane table move breaks only inside a layer (sbml >= mol by construction). The only
question is whether (c) two places and (d) dashed transport are "missing reactions" (a missing or dashed transport). Moving them across
still leaves place the majority: b1 48 vs 18 (73%), b2 45 vs 14 (76%), w1 38 vs 22 (63%), w2 43 vs 19 (69%); w1 clean 20 vs 11, w1 repeats
18 vs 11, w2 clean 22 vs 11, w2 repeats 21 vs 8.

## What the report left out (my what-if C2, copies in memory, upper bound)
Where the placed steps' places come from (counted steps): b1 129 from an enzyme annotation, 74 inferred from neighbours, 12 with no place_from,
122 unplaced; b2 145, 67, 8, 120; w1 98, 42, 5, 127; w2 99, 53, 5, 113. So nearly every (a) split is between an unplaced step and a step
whose place is the enzyme's place or was copied from one.
C2: keep only places with no place_from (molecules of the other steps go to not_stated). Pieces: b1 46 (from 95, mol 39), b2 39 (88, 36),
w1 51 (90, 48), w2 50 (92, 47). That removes 49 of 56, 49 of 52, 39 of 42 and 42 of 45 place breaks, and it makes no join a source does not
back (it claims no place). RESULT.md's caution (what-if A joins rest on no record) is right for A, but it reads as if the fix needs a place
to be found. C2 says the opposite route works: stop writing the enzyme's place onto its molecules. This supports the named next job more
directly than the report does. A cruder C (only enzyme-annotation places dropped, neighbour copies kept) gives 101, 94, 75, 77: worse than
today, because the copied places are left stranded. So the next job must treat the neighbour-copied places with the enzyme place.

## Findings
None blocking. Notes, none of which changes the answer:
1. describe.py 340 `core or all_steps` vs script `core`: row 542 only, reported.
2. count432.py 93: neighbour transports left out of joins; measured zero effect on all rows.
3. count432.py 249-251: file-check transport union over-joins; can only raise disagreements, none seen.
4. count432.py 174: (h) joins through water and H+; molecule layer only, at most 3 breaks per run.
5. Process: the user asked for the slim-coder agent to write the script; RESULT.md says it was not used. Main session or PO call.

## Steps gained and lost
None: a count on saved runs, no pipeline change, no step added or removed. Lines: 0 in t2pw_slim/, 0 in tests/ (script 288 lines in scratch).

## Not checked
- tests/unit not run: no slim change.
- Causes on the other 113 rows beyond the csv totals; I recounted 6 rows by hand and all rows only for the neighbour-transport and C/C2 sums.
- Whether the (h) rows (b1 504, w1 529 541 552, w2 541 552) are really (g).
- No biology judgement of whether each place is right.

## For the product owner
Whether molecules of a step placed only by its enzyme's annotation (and of steps that copied that place) should be written unplaced in the
SBML. C2 says that joins most splits, at the cost of less place in the file.
