# Handoff, 2026-12-30

Branch `slim/loop`, code at `5f48ed79`. Job table, rulings and all counts: `docs/output_quality/evidence/2026-12-29/FIX_PLAN.md`.
Focus set by Angad on 2026-12-30: good extraction from papers and databases. Labels in all counts are AI-made.

## Merged this round
| Job | What | Result in replay |
|---|---|---|
| 290, 291 | Same Rhea id and same main molecules is one step; one molecule under two names is joined | see FIX_PLAN |
| 283 | One function finds the title molecule | see FIX_PLAN |
| 298 | SBML says when a direction is not recorded | text only |
| 300 | A molecule with no ChEBI id takes it from the Rhea record on its step | 7 ids, 0 wrong, 5 repeats joined |
| 304 | A stored "not found" is asked again after a day | 56 of 56 ChEBI answers were false; 1 right step gained in 6 rows |

300 and 304 have not been in a live run.

## Counted or built, and not merged
| Job | Why |
|---|---|
| 296 (A) | 4 steps against a mark of 5 |
| 297 (C) | Mark met, but an id on `Part` would fix no confirmed step for sure. 300 was built instead |
| 301 (P1, AraCyc by molecule ids) | Marks met, gain too small: 4 more reactions in 152 rows, and 1 wrong one |
| 305 (AraCyc `<-->` entries) | 5 repeats against a mark of 0. Fault open as A218 |

## Open work, in order
1. **295, live test.** Commit `e294de91` on `slim/fetch-j295`, reviewed. The test stopped at its $0.15 limit: 23 of 40 runs, $0.136. Round 2 has only h_203 on both sides (h_205 on side a).
   The results are UNREAD on purpose. Do not read them before both rounds are whole. Finishing takes 17 runs, about $0.10, and needs Angad's yes.
   Then: raise the 0.15 in `C:/t/plant50/t295/run.sh`; from that folder `bash run.sh 2 C:/t/frz-295a C:/t/frz-295b > run2b.out` in the background (finished runs are skipped); run `cmp.py` (sha1 `4dab9f33`) in the bounded wrapper;
   a fresh reviewer labels `blind.txt` by `C:/t/slimfetch/j295lab/JOB.md` without seeing `key.txt`. Marks, all four needed: right gained minus right lost at least 5; wrong gained at most 1; at most 2 of 10 rows with fewer confirmed steps in both runs; search calls per row not above the cap.
   Pass: merge by merge-tree. Fail: drop. Report gained, lost, wrong, cost, and push one or two before and after drawings with no paper text.
2. **299**, "both ways" only with a source. Coder at work in `C:/t/slimfetch/wt299`, nothing committed when this was written. Marks in `C:/t/slimfetch/j299/JOB.md`. Then a fresh reviewer.
3. **306**, follow-up of 304: a molecule that moves to its charged form's ChEBI entry loses HMDB, PubChem, CAS and DrugBank ids in 4 rows (`lookup/compounds.py`, cross-references are read from one entry only).
4. **302** (P2), MetaNetX, count only: repeated steps left after 290, 291 and 300 that share one MetaNetX reaction id. The 5 repeats of job 305 are good test cases. Check the licence first.
5. **303** (P3), BRENDA: do not download, the licence is Angad's to accept. List what it would be used for.
6. **293**, **284**, **287** as in FIX_PLAN. 284 must read a missing formula as "cannot tell".
7. The planned live check of all merged jobs, on unused names. It is also the first live run of 300 and 304.

## For Angad to decide
1. Finish the live test of 295 for about $0.10 more?
2. Is a Rhea match alone enough to confirm a paper step? It is 194 of 2,816 confirmed steps (6.9%), plants 154 of 1,116 (13.8%). About half were matched by molecules alone, and Rhea names no organism. Recommended: yes, with a label on the page.
3. Is an AraCyc entry enough, when its files do not mark computer predictions? Today a match by pathway name already counts. Recommended: keep that, with a note on the page.
4. What counts as an overall pass for the scorecard, and whether the four held parts (`HAND_JOBS.md`) may be worked on.

## Rules that bite
- Jobs a safety filter stopped stay stopped, and the four held parts stay held. New steps next to a gap (stopped jobs 152 and 185) and steps faded for a missing gene (stopped job 154) were left out of 301 for that reason.
- The off-limits paths are at the end of every `JOB.md`. No glob over `C:/t/fast` or `C:/t/slimfetch`.
- Since 304 an old "not found" counts as a cache miss in a replay. Scripts that stop on a miss, such as `C:/t/slimfetch/j294/replay.py`, now stop on those rows.
- Every reviewer is also asked where else in the code the same thing is decided.
- Weekly usage 64% at the last reading. Stop at 90%. It resets on 2026-12-31 at 12:00.

## Worktrees for Angad to clear
`C:/t/slimfetch/`: wt281, wt283, wt285, wt289, wt290, wt291, wt298, wt300, wt304, wt305. Keep wt295, wt299, `C:/t/frz-295a` and `C:/t/frz-295b` until 295 and 299 are settled.
