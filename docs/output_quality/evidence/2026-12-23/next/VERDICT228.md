# Job 228 review: REQUEST CHANGES (one small fix)

Reviewed: branch slim/fetch-j228, commits e04d1312, 0692a1e0, 0b885b7b on d6be88b5. Labels in this file are AI-made, each from the
cited Rhea, Reactome or ChEBI record. No curator checked them.

## Finding 1, blocks: a class is joined to one member, and a wrong step comes out
- Code: `slim/t2pw_slim/lookup/record_join.py` line 54 to 55 (elimination in `read_ids`) and line 107 (`partner` accepted as it is).
- Saved case: `C:/t/slimfetch/j206/meas/new/fresh24_203/pathway.json` (also j206/open, j207/meas, j207/open: 4 files, all of Dec 26).
  Step r39 (solid): d-aspartate + dioxygen + H2O -> alpha-ketoacids + ammonia + hydrogen peroxide, cites RHEA:12512.
  Everything but "alpha-ketoacids" matches, so by elimination it reads CHEBI:16452 and joins "oxaloacetate".
  `_one_compound` rewrites every step. Dashed r35 "D-Ser -> alpha-ketoacids + ammonia" becomes "D-Ser -> oxaloacetate + ammonia".
  Rhea RHEA:70951 gives 3-hydroxypyruvate for D-serine. So a wrong step is made, and a class is joined to a member on a solid step.
- fresh24_203 is one of the coder's own replayed rows. Today it escapes by luck: "ammonia" (CHEBI:16134) does not carry the synonym
  "NH4+" in this run, so a second molecule counts as unmatched. In the j206 and j207 runs it carries it. Nothing in the code looks at the class.
- Literal cases, final code (`lit.py`): "hexose" joins D-glucose, also with `is_class=True`; "amino acid" joins L-alanine;
  "serine/threonine" joins L-serine; "GM1,GA1" joins GM1 when the rest of the step matches; "malate" on a step with a wrongly cited
  lactate record joins L-lactate, also when it has its own HMDB and PubChem ids (line 56 looks at chebi, kegg and inchikey only).
- The report says of this case "no saved row does this". That was checked on j215/out_new only. False over 41,599 saved runs.

Smallest fix, tried in a scratch copy (`condition.diff`, +5 -1 lines): an id read by elimination joins only when another step that
cites the same record already holds the partner. That is the case where a step is really drawn twice.

| | final commit | with the condition |
|---|---|---|
| open rows with a gain | 8 | 8 |
| solid repeats folded | 10 | 10 |
| dashed repeats folded | 4 | 2 |
| joins on open rows | 17 | 10 |
| alpha-ketoacids to oxaloacetate | joined | not joined |

It gives up 7 joins without a gain on solid steps: Ac-CoA, /H9251-ketoglutarate, 2 H+, 5,10-CH2-THF, s-ureidoglycolate (3 rows; two dashed
repeats there stay). Add the alpha-ketoacids step as a unit test. Correct ERRORS row A214 ("all the same molecule") and the report.

## Notes, do not block
2. "GSA/P5C" (row g_5, fast/j58 and fast/j62c/plants) joins L-glutamate 5-semialdehyde. A lumped name of two molecules in equilibrium.
   It folds two true repeats (RHEA:25160, RHEA:30235; solid 49 to 47). The condition does not stop it. Label: cannot tell. See "product owner".
3. dev24/123 is on the brief's never-open list. `replay.sh` leaves out only lines that start with `hold/`, so it was replayed in both legs
   (replay.log lines 93 and 94, totals only) and cmp.py read it. The report says hold rows were not opened. No step of it was printed
   or tuned on. The right total is 102 rows. I left it out.
4. A PathBank id is lost when the joined compound had one and the kept one has none: PW_C003015 (fresh24_207), PW_C000795 (g_68, g_88).
   `_one_compound` does not move ids; `join_defined` copies them first. Two lines.
5. fresh24_205: "2 H+" joins H+ and the amount 2 is gone (RHEA:30235 has two H+). Same molecule. The condition removes this join.
6. set32_s_spermidine: the paper quote of dashed r2 (PMID:19603518) goes to `rejoined`, not to the evidence of r13. This is how job 219
   (`fold_dashed`) works. Not new, not a fault of this job.

## Does the gain count under the brief's words
My count, `mine.py` (replays) and `open.py` (saved rows). Pieces of solid steps fall in 0 rows, in both.

| row | what happened | gain by the brief | full replay |
|---|---|---|---|
| fresh24_207 | r19 folded into r17, both R-HSA-1482976 | yes, repeat | yes |
| pb36_10 | r5 into r3, both RHEA:24520 | yes, repeat | yes |
| pb36_30 | r17 into r7, both RHEA:30571 | yes, repeat | yes |
| set32_s_spermidine | r3 into r16 (RHEA:12721), r4 into r15 (RHEA:19973) | yes, 2 repeats | yes |
| pb36_27 | dashed r2 and r3 now meet solid r1 | yes, dashed to solid | yes |
| g_16 | r4 into r33 (RHEA:32263), r5 into r34 (RHEA:32267) | yes, 2 repeats | no, stage only |
| g_58 | r17 into r2 (RHEA:19973), r20 into r1 (RHEA:12721) | yes, 2 repeats | no, stage only |
| g_9 | r74 into r2, both RHEA:14329 | yes, repeat | no, stage only |

So 5 rows in the replay, exactly the mark, and 8 of 202 with the stage applied to saved files. The mark on rows is met. The mark of
0 class joins held on the coder's rows and fails on other saved runs of one of them.

NOW.md asked whether this connects routes. The answer is no: 0 solid pieces joined. One row gets two dashed steps attached.

## Solid steps that left the set, row by row
| row | step | label |
|---|---|---|
| fresh24_207 | r19 CDP-DAG + myo-inositol -> PI + CMP + H+ | repeat of r17 |
| pb36_10 | r5 saccharopine -> aminoadipate semialdehyde + glutamate | repeat of r3 |
| pb36_30 | r17 DHBA + serine + ATP -> enterobactin | repeat of r7 |
| set32_s_spermidine | r3 putrescine -> spermidine; r4 spermidine -> spermine | repeats of r16, r15 |
| g_16 | r4 GABA + pyruvate; r5 GABA + glyoxylate | repeats of r33, r34 |
| g_58 | r17 Spd -> Spm; r20 Put -> Spd | repeats of r2, r1 |
| g_9 | r74 3-PHP + Glu -> PSer + 2-oxoglutarate | repeat of r2 |

Lost: 10 repeats, 0 right, 0 wrong. Gained new solid steps: 0. Replayed rows: solid 1,607 to 1,602 on 102 rows.
Dashed folds: g_16 r25, set32_s_spermidine r2, g_68 r53, g_72 r33. All repeats.
Known steps 624 to 625 of 873, extra 403 to 400 (summed again from score.txt). The +1 is pb36_27 r1, found once its names are right.

## The 4 steps that go from filled to stated
| step | kept | lost |
|---|---|---|
| spermidine r15 | RHEA:19973, both enzymes, cytosol; gains the paper | nothing |
| spermidine r16 | RHEA:12721, both enzymes, cytosol; gains the paper | nothing |
| g_16 r33 | RHEA:32263, enzyme, L-alanine; gains the paper and the place mitochondrion | nothing |
| g_16 r34 | RHEA:32267, enzyme, glycine; gains the paper and the place mitochondrion | nothing |
The folded copy was already stated by that paper, so the new status is right.

## Code changed after the replays
record_join.py was last written 15:33:38, after the replays (15:32). I replayed the 7 rows with a join, and pb36_17, on the final commit.
Reactions, transports, compounds and proteins are byte-equal to the coder's replay in 8 of 8 rows. Notes differ only in the text
of a failed Europe PMC download (3 rows). On saved rows the final commit gives the same 17 joins, 10 solid folds, 4 dashed folds. pb36_17: 0 joins.
The final commit over all 102 j228base replay files gives the same 9 joins in the same 7 rows (basej.py).

## Joins on rows the coder did not name
41,599 saved run files, 1,323 folder names (many are repeats of one row), hold rows, j226, read10 and new30 left out, cached answers only.
50 different pairs, 1,980 joins. By name: 32 pairs, all the same molecule by the two names and the ChEBI entry. By elimination: 18 pairs, 16 the same, 1 wrong
(alpha-ketoacids), 1 cannot tell (GSA/P5C). The first commit made more wrong ones (amino acid to L-alanine, alpha-keto acid acceptor
to pyruvate, GM1,GA1 to GM1); the second commit removed those.
D/L: "D-Ser" joined only D-serine. No epimer or D/L join seen.
6,709 Rhea and 187 EBI requests were not in the cache, so some joins of old runs were not seen.

## Size and worth
t2pw_slim +112 -1, tests +44, ERRORS +1. record_join.py 111 lines, run.py 400 of 400 (the next stage needs a line freed).
Plainly: a poor return. 10 repeats fewer in about 200 rows, 0 new right steps, 0 routes connected, 8 rows better. It is not harmful once the
condition is in, and it needs no model call.
- Smallest version with the whole gain: this file plus the condition. I tried one without reading any record (`small.py`, about 20
  lines: two steps cite one record and differ by one id-less molecule). It keeps all 10 folds but joins "[thyroglobulin]-L-tyrosine"
  to L-tyrosine (dev24_110) and "(de)guanosine" to guanosine (g_86). So the record has to be read.
- Rhea alone (without the Reactome branch, about 6 lines less) should keep 9 of 10 folds in 6 rows and lose fresh24_207 and pb36_27. Read from the
  cited records, not run.

## Failure paths
One record off, one ChEBI entry off, empty pathway: the coder's fail.py shows each costs that item only, with a note. I read it and the code
agrees: FetchError is caught per record and per ChEBI entry, `_soft` catches the rest. A name written another way was run in lit.py.

## Rules
688 unit tests pass, 0 surviving processes. No t2pw import, no environment read, no mocks, no names or ids in the rule. Files outside the brief: none.
Merge with slim/loop 2ef53b8d shows no conflict (git merge-tree).

## Not scored, not checked
- KEGG answers missing in both legs: fresh24_208, fresh24_211, fresh24_214, dev24_117. Not scored.
- g rows cannot be replayed in full (no capture). No live row. No drawing or SBML opened. Hold rows, j226, read10, new30 not opened.
- My replays asked the model for nothing; the route question missed the cache as in the coder's.

## Only the product owner can decide
- Is a lumped name such as "GSA/P5C" allowed to become one member when both steps cite the same record?
- Is folding 10 repeats in 202 rows worth about 115 lines, given that it does not connect routes?

## Files
mine.py, open.py, wide.py, lit.py, where.py, show.py, small.py, filt.py, rep.py, replay.sh; outputs mine.txt, wF.txt (final, all files),
wX.txt (with the condition), condition.diff; out/final (my replays); fix/ (scratch copy with the condition).
