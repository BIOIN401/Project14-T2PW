# Review of job 433 part 2 (B2, ac0dcbcb) and the merge candidate 0b782392..ac0dcbcb. Reviewer 2 verdict

Read only. Code read with `git -C C:/t/slimfetch/wt423` and from `git archive` exports in C:/t/slimfetch/j433rev2/{tree,base}. Every script
ran through bounded_run.py, 0 survivors each time. No model call, no web or KEGG request. My scripts: rc.py (recount from the written
outputs), rc2.py (every B2 pointer against its record, drawing changes), probe.py (failure paths, duplicate steps). Logs in logs/.

## Verdict: APPROVE FOR MERGE

B2 does what JOB2.md asks and only that. It is general and has no ids. My recount from the written files matches tables2.md on every
count I checked. All six marks pass for B2 in all four runs. No solid step or SBML reaction is lost or gained. The rule checks pass. The one
unit failure also fails on the 0b782392 export. Finding 1 is latent: it shows in none of the 120 saved rows. I recommend a follow-up, but it
does not block.

## Findings

1. **Identical unplaced steps can now be drawn in one place and written in another (note, does not block; latent).**
   vendor/diagram/render.py build(), merge signature `ms` (about line 373): it keys on entity type and key, the step's place and the direction.
   It does not key on the participant's own `biological_state_key`. Before B2, a step's cells depended only on the molecule and the step's
   place, so two identical steps always agreed. With B2 they also depend on the step's own record. So two identical unplaced steps with
   different records can differ. probe.py, literal case: r2 and r4 both turn b into c with no place. r2's record says Plastid, r4 has none.
   Where gives r2 b = None and r4 b = cytosol. The drawing merges r2 and r4 into one junction and draws b and c in "not stated". The SBML
   writes r4's b and c in cytosol. Over the 120 saved B2 rows, duplicate groups whose molecules are placed differently: 0. So mark 4 holds
   on the data. Smallest fix: add `pk(x, r)` to the two frozensets in `ms` (two changed lines in render.py, noted in vendor/__init__.py).
2. **The KNOWN filter is right, with one small hole (note).** Values outside places.KNOWN are "Membrane" (job 108: says no membrane),
   and "Chromosome", "nucleoplasm", "plasmodesma", "cell projection", "membrane raft" and the like. Over all 529 B2 pointers, a record names
   only places outside KNOWN in one case: w1 and w2 545 r10 ("Chromosome", 3 molecules each, pointed to cytosol). The organism is
   Staphylococcus aureus. A bacterial chromosome sits in the cytosol, so this is no contradiction. Counting every key would wrongly block it,
   and every bare "Membrane" record too. The hole: a record that names only a compartment outside KNOWN (probe: "Endosome" alone) does not
   stop a pointer. The data has no such case. In every other case with a non-KNOWN value, a KNOWN value of the same record already matches.
3. **A false contradiction costs one pointer (note, conservative).** w1 530 r29: c2 points to the step-place key `trichome_plastids`, which
   places.py does not fold into plastid. The record names plastid among four places, yet it counts as a contradiction. This loses a
   place only, never a step. (r1 in the same row is a real contradiction, ER and nucleus.)
4. **Small notes.** where.py imports the private `db_place._key`. It works, and place_names in db_place uses the same function. Pre-existing
   and not this change: vendor/layout_metrics.py lines 683 to 685 import t2pw inside a function, and render.py line 25 reads the
   environment. Both are the same on 0b782392.

## Check 1: the fix against JOB2.md
where.py rule(): `rec` holds the KNOWN keys of each step's recorded_places, read with `_key`. A pointer is dropped only when `rec` is
non-empty and no key k has k == to, INSIDE[k] == to or INSIDE[to] == k. That is the same one-level INSIDE relation rejoin._place_ok uses.
`to` is the place after home(), so a record "chloroplast stroma" against a folded plastid still points. No record (or only non-KNOWN
values): it points as before. The fix only ever sets `to` to None, so B2's pointers are a subset of B's. The SBML note line and dashed steps
are unchanged. Failure paths (probe.py): an empty list, an empty string, a bare "Membrane", "Endosome" alone and "cytoplasmic" all point.
"Plastid, chloroplast stroma", "Secreted" and "Nucleus" against cytosol do not. No crash. The test is pure, on literal Pathways, and
covers the three cases JOB2 names.

## Check 2: my recount (rc.py, libsbml species mapped back to molecule and compartment, the _Text link rule, solid core non-idle steps,
solid non-neighbour transports; cut = an unplaced step keeps only its largest real place, ties to the first key as where.py does)

plain / cut pieces, link pairs placed / all, link pointers, pointers against the record (KNOWN rule):

| row | today | B | B2 | B2 pointers against record |
|---|---|---|---|---|
| b1 412 | 4/4, 6/15 | 3/3, 8/15, 2 ptr (2 contra) | 4/4, 6/15, 0 ptr | 0 |
| b1 502 | 4/4, 34/40 | 1/1, 38/40, 4 ptr (3 contra) | 3/3, 35/40, 1 ptr (r15 c24 cytosol) | 0 |
| b1 509 | 5/5, 17/21 | 4/4, 19/21, 2 ptr (2 contra: record cell_wall, extracellular) | 5/5, 17/21, 0 ptr | 0 |
| b1 519 | 3/3, 15/31 | 1/1, 19/31, 4 ptr (2 contra: plasma_membrane) | 2/2, 17/31, 2 ptr (r9 cytosol) | 0 |
| w1 527 | 13/13, 26/45 | 7/7, 32/45, 6 ptr (3 contra) | 10/10, 29/45, 3 ptr (r7, r42, r43 cytosol) | 0 |
| w1 530 | 3/3, 2/16 | 2/2, 4/16, 2 ptr (2 contra, see finding 3) | 3/3, 2/16, 0 ptr | 0 |
| w2 527 | 13/13, 26/45 | 7/7, 32/45, 6 ptr (3 contra) | 10/10, 29/45, 3 ptr | 0 |
| w2 554 | 4/4, 8/18 | 2/2, 13/18, 5 ptr (1 contra) | 3/3, 12/18, 4 ptr (er_membrane) | 0 |
| b1 403 (my choice) | 6/6, 83/113 | 2/2, 92/113, 9 ptr | 2/2, 92/113, 9 ptr | 0 |
| b1 501 (my choice) | 10/10, 47/70 | 5/5, 54/70, 7 ptr (peroxisome) | 5/5, 54/70, 7 ptr | 0 |

Rows where B2 changes B's pieces (all four runs): b1 412, 502, 509, 519; b2 412, 502, 509, 519; w1 527, 530; w2 527, 554. This is the
coder's list.
B2 pointers against the record, all four runs: 0 of the link pointers (rc.py), and 0 of all 529 B2 pointers, every molecule and every step
Where reads (rc2.py). Under the same KNOWN rule, B had 9, 11, 6, 5 link-pair contradictions (b1, b2, w1, w2). The coder's 13, 21, 11, 9
count every molecule, not link pairs only. The coder's pointer totals (126 + 115 + 157 + 131 = 529) match mine.
The written SBML equals what the committed code gives: Where(pw).of vs the SBML species, 0 differences in every B2 row.

## Check 3: the six marks, B2 against today (my recount; each equals tables2.md)

| run | cut pieces today / B / B2 | crossings B2 | link pairs placed today / B2 | solid lost / SBML rx lost, gained | page joined, SBML split | SBML vs drawing | invalid |
|---|---|---|---|---|---|---|---|
| b1 (29) | 95 / 59 / 64 | 4 | 497 / 550 of 778 | 0 / 0, 0 | 0 | 0 | 0 |
| b2 (29) | 88 / 54 / 60 | 2 | 506 / 555 of 779 | 0 / 0, 0 | 0 | 0 | 0 |
| w1 clean 23 | 54 / 38 / 39 | 0 | 228 / 249 of 456 | 0 / 0, 0 | 0 | 0 | 0 |
| w1 repeat 7 | 36 / 24 / 27 | 0 | 93 / 105 of 154 | 0 / 0, 0 | 0 | 0 | 0 |
| w2 clean 23 | 56 / 39 / 39 | 1 | 262 / 286 of 460 | 0 / 0, 0 | 0 | 0 | 0 |
| w2 repeat 7 | 36 / 23 / 27 | 0 | 90 / 103 of 147 | 0 / 0, 0 | 0 | 0 | 0 |

(1) pieces fall in all four runs and all groups. (2) 0 solid steps lost, by step id and by SBML reaction id. (3) 0 rows. (4) 0 solid core
steps where the link (molecule, place) set of the SBML differs from the renderer's participant nodes (render.build on the committed
to_drawing_model). (5) libsbml read errors 0, unmapped species 0. (6) the share of placed link molecules rises in every group. Solid core
steps with a place are unchanged. One definition difference, as the first review found: for w2 repeat, the coder has 64 solid core
steps and I have 65 (w2 529 has one idle step).

## Check 4: rules on the whole candidate
Files: describe.py 392, drawing.py 387, sbml.py 308, where.py 102, test_j433.py 82. render.py (4018) is vendor, which is exempt. No new
t2pw import. No new environment read. No mocks: test_j433.py builds literal Pathways. The vendor edit is noted in vendor/__init__.py, as
RULES.md asks. Rule A (f0ed05be) is not an ancestor of ac0dcbcb. slim/loop has no change under slim/ since 0b782392.
No pathway, compound, reaction, EC or row id was added (grep of the added lines, and I read every changed line).
Lines added / removed, t2pw_slim then tests: whole candidate +141 -49 / +82 -0. The fix alone +9 -2 / +14 -0.
Drawings: today vs slim/loop differ in exactly 6 rows (b1 504, b2 504, w1 526, w1 535, w2 526, w2 535), the PART_OF fold the first review
described. Every row whose B2 drawing differs from today has at least one B2 pointer (rc2.py, 59 rows). So no other drawing change.
The rows rc.py flagged as "no link pointer" (b2 509, b2 512, w1 and w2 529, w1 and w2 552) carry pointers on molecules that are not link
molecules.

## Check 5: unit tests (export of ac0dcbcb, bounded_run, PYTHONPATH and --cwd on the export, --basetemp parent made first)
819 passed, 1 failed: test_lookups short-symbol (N2 vs Nitrogen). It also fails on the 0b782392 export (1 failed, 7 passed in
test_lookups.py), because a data file git does not track is missing from an export. It is not this change. The coder's 820 in wt423 agrees.
0 survivors.

## Steps gained and lost
None in B2 against today: no solid step and no SBML reaction leaves or enters. So no step needs a label. The changes are where molecules
are written. B2 removes only pointers: the 13 + 21 + 11 + 9 that B had against the record, all molecules counted.

## What the report left out
- The latent drawing merge of identical unplaced steps (finding 1). It is new with B2, because pointing now depends on the step.
- That the KNOWN filter lets a record with only non-KNOWN places through. The data has one such case, S. aureus "Chromosome", and it is harmless.
- The trichome_plastids false contradiction in w1 530 (finding 3).
- That its "against the record" counts are over every molecule, while mark 6 and the pieces are over link molecules.

## Not checked
The drawings by eye. The biology of the remaining pointers beyond the recorded places in pathway.json (no web). The causes-of-breaks
table, which I did not recount. Hold rows are not involved.

## For the product owner
Should a record that names only a compartment places.py does not know (for example Endosome) also stop a pointer? Today it does not.
