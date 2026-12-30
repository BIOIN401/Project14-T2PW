# Handoff, 2026-12-30

**Morning state.** Branch `slim/loop`, code at `90e629d0`, 791 unit tests pass, 24,613 package lines. All of it is on GitHub, but not the 55 old laptop-only branches (see below).

## The night in short
| What | Result | Where |
|---|---|---|
| Faults ranked by how many pathways they touch (307) | done | `../2026-12-29/FIX_PLAN.md`, last section |
| 284: the page says whether the title molecule is made | merged | A222 |
| 287: the page says what backs each step | merged after two fixes | A224 |
| 308: spelling rules for missing ids | no: 0 new right steps against 20 | A221 |
| 310 target first, 311 outline first | stopped by a safety filter, not retried. 312 and 313 fall with them | `IDEAS.md`, `../../HAND_JOBS.md` |
| Live check, old code against new, 10 names, two runs a side | no harm seen, no clear gain. One repeat joined in one run | `LIVE_CHECK.md`, `pics/dethiobiotin_*.png` |
| Overnight batch, 84 unused names | all ran, 60 have confirmed steps, 26 make the title molecule in one piece with no repeat | `NIGHT_BATCH.md`, `pics/*_batch.png` |

**Next step.** The main problem has not moved: nothing merged this round makes pathways fuller. The two ideas that aimed at it are the stopped ones, now in `HAND_JOBS.md` for Angad. A small one that is free: A225, one reaction confirmed in both directions, to be counted on the saved files first.

**Branches only on the laptop.** The push of 55 old branches was refused by a permission rule. Angad can run it in Git Bash from the repo folder: `xargs git push origin < C:/t/slimfetch/j307/branches.txt`

Job table, rulings, counts and the ranking of what keeps whole pathways from being good: `docs/output_quality/evidence/2026-12-29/FIX_PLAN.md`.
Labels in all counts are AI-made. The part below was written by the other session, "Plant pathways batch run", now finished.

## Settled in that session
| Job | What | Result |
|---|---|---|
| 290, 291 | Same Rhea id and same main molecules is one step; one molecule under two names is joined | merged |
| 283 | One function finds the title molecule | merged |
| 298 | SBML says when a direction is not recorded | merged |
| 299 | A KEGG map step does not claim to run both ways without a source | merged, one line. Left over: A223 |
| 300 | A molecule with no ChEBI id takes it from the Rhea record on its step | merged. 7 ids, 0 wrong, 5 repeats joined |
| 304 | A stored "not found" is asked again after a day | merged. 56 of 56 ChEBI answers asked again were false |
| 295 | The search is shown which first steps have no database record | **dropped** after its live test: 1 step gained, at most 4 possible, against 5. `live295/RESULT.md` |
| 296, 297, 301 | Counts | not built, or built smaller as 300 |
| 305 | AraCyc's reversible entries | dropped, 5 repeats against 0. A218 |
| 306 | Lost cross-references of a charged form | closed, 4 of 267 rows. A220 |

299, 300 and 304 had their first live run in the check above.

## What that session learned
- Two equal live runs differ by up to 5 confirmed steps on one pathway. A change that moves 1 to 3 steps cannot be seen in two runs a side.
- Joining and id fixes tidy a pathway and rarely add a step. None of the changes here made a whole pathway clearly better. That is the open problem, and the ranking in FIX_PLAN says where it sits.
- One model reply can run on to its length limit: $0.047 and 10 minutes for one run, where most cost under $0.01. A money stop checked before each run can overshoot by that much.

## Money and usage
Round: about $0.94 of the $3 cap ($0.25 test of 295, $0.07 live check, $0.57 batch, the rest smaller). Weekly usage 68%, stop at 90%, reset 2026-12-31 12:00.

## For Angad to decide
1. Is a Rhea match alone enough to confirm a paper step? 194 of 2,816 confirmed steps (6.9%), plants 154 of 1,116 (13.8%). About half were matched by molecules alone, and Rhea names no organism. Recommended: yes, with a label on the page.
2. Is an AraCyc entry enough, when its files do not mark computer predictions? Today a match by pathway name already counts. Recommended: keep that, with a note on the page.
3. Should a dashed step that KEGG draws both ways get two arrowheads, with KEGG named as the source (A223)?
4. What counts as an overall pass for the scorecard.

## Rules that bite
- Jobs a safety filter stopped stay stopped. See `docs/output_quality/FILTER_STOPS.md`, which now also holds 310 and 311, and `HAND_JOBS.md` for the held parts.
- The off-limits paths are at the end of every `JOB.md`. No glob over `C:/t/fast` or `C:/t/slimfetch`.
- Since 304 an old "not found" counts as a cache miss in a replay. Scripts that stop on a miss, such as `C:/t/slimfetch/j294/replay.py`, now stop on those rows.
- Every reviewer is also asked where else in the code the same thing is decided.

## Worktrees for Angad to clear
In `C:/t/slimfetch/`: wt281, wt283, wt285, wt289, wt290, wt291, wt295, wt298, wt299, wt300, wt304, wt305. Also `C:/t/frz-c3ba`, `C:/t/frz-295a`, `C:/t/frz-295b`. Keep `C:/t/slimfetch/mrg`: merges are tested there.
Also wt284, wt287, wt308, wt310, wt311, `C:/t/frz-8031`, `C:/t/frz-a44c`, `C:/t/frz-90e6`.
