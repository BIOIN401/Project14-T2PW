# Fast iteration scores, 2026-12-21

All runs are cached reruns from frozen worktrees, 2 rows at a time, combined request rate kept at one default
process (PAR_TOTAL=4). Scripts and sets are in this folder (`par2.sh`, `row.sh`, `fastscore.py`, `pbscore.py`).
pb36 gold is built from the PathBank database after the runs finished, cached in scratch (`C:/t/fast/pbgold/`),
never in `slim/tests/gold`. Hold rows (19, 20, 22, 24, 25, 28, 29, 31, 33, 36) are reported as totals only.

Keys: `s_` scored set, `p_` pb36 tuning row, `g_` plant row (only solid and possible counts; no gold).

## Baseline, code eba30c46 (24 rows)
See `base24_eba30c46.txt`. Scored and pb36 rows:
s_carotenoid 36/42 (16 extras), s_folate 6/15 (21), s_histamine 11/17 (8), s_pterin 3/8 (9),
p_1 13/17 (15), p_3 6/11 (11), p_9 0/40 (0), p_15 16/43 (19).
Plant name fixes: rows 30, 33, 35, 38 now give output; row 34 (2-methylpropanal) still finds no paper.

Hold rows on eba30c46: 45/135 found, 93 extras, 4/10 passing.
(Hold rows on ce01af6b, the pb36 batch: 47/135, 95, 4/10.)

## Job 58, solid only on the own KEGG map (branch slim/fetch-j58, not merged)
Fast set against the baseline: p_9 0 to 28/40 (extras 0 to 12), s_histamine 11 to 14, p_1 13 to 11 (extras 15 to 11),
s_folate 6 to 1 (extras 21 to 12). Plant solid counts fall on rows 2, 3, 9 and rise on row 5 (the new row 5 steps are
wrong, per the review). Hold rows: 49/135, 79 extras, 5/10.
Review: `job58_review.md` (approve with conditions; condition A needs the PO).

## Job 59, off_route fallback and SBML no-change filter (merged f1bbe76e)
Fast set: no found or pass change. Extras fall on p_1 15 to 14, p_15 19 to 17, p_3 11 to 5 (9 steps demoted, all
extras). Plant row 60: one step demoted (right). Other rows unchanged.
pb36 row 4 (tuning, not in the fast set): 11/18 to 10/18, extras 12 to 11, still passing. The lost step is
F6P to G6P; cause is the glucose 6-phosphate identity split (ERRORS A42).
Hold rows: 45/135 found, 92 extras (93 before), 4/10.
Review: `job59_review.md` (approve with conditions; conditions 1 and 2 done).

## Model test, claude-sonnet-5.5 against gemma-4-31b (10 rows, eba30c46)
s_folate 6 to 11/15 (extras 21 to 37, now passing). s_histamine 11 to 10 (extras 8 to 5).
Plant judgement (`model_test_judgement.md`): of the solid steps found by only one model, gemma has 5 right,
51 outside the pathway, 12 wrong; sonnet has 9 right, 50 outside, 10 wrong, 5 not judged. Wrong steps from papers
do not fall (5 against 6). Kept papers differed in all 8 judged rows, so paper choice drives most of the change.
One run each.

## Job 58 merged (1134335a, on top of job 59), full baselines, run 2026-12-21 to 22
Folders `C:/t/fast/m58/{fast,pb36,set32}`. Tables: `m58_pb36_tune.md`, `m58_set32.txt`.
- Fast set, 8 scored rows, against job 59: found 91 to 115 of 193, extras 90 to 89, passing 4 to 5.
- pb36 tuning, 23 rows: 405/672 found, 303 extras, 12 passing (ce01af6b: 240/672, 260, 7).
- Hold rows: 49/135, 78 extras, 5/10 (ce01af6b: 47/135, 95, 4/10).
- 32 scored rows: 204/289, 217 extras, 27 passing (final55: 205/289, 240, 28). Cysteine falls 6 to 2 of 9 (joint map title).

## Job 60, own map by main words, and orient on weak directions (merged bc210c4d)
Folders `C:/t/fast/j60/{fast,pb36}`. Live, against the job 58 baselines:
- Fast set: found 115 to 127, extras 89 to 103, passing 5 to 6. s_folate 1/15 (12) to 8/15 (30), p_9 28/40 (12) to 33/40 (8), others unchanged.
- pb36 rows 5, 8, 9, 10, 14, 16, 17: found 212 to 230 of 282, extras 135 to 149, passing 6 to 7. Row 14 19 to 32 of 41; row 10
  8 to 7 of 11 with extras 3 to 17 (it now reads KEGG's lysine degradation map, not the biosynthesis map).
- Hold rows not run live on this code yet. Review: `job60_review.md`.

## Job 64, stray brace in names (merged 26901be9)
Replay only: p_15 extras 17 to 10, found 16/43 unchanged. Review: `job64_review.md`.

## Job 61, audit of dashed steps (no code)
`job61_possible_audit.md`, `job61_review.md`. After job 58, tuning rows: 405 found, 88 dashed, 179 absent.

## Job 62, which rules pay (merged 1d3d7dcb, partly reverted in 9fb871fe)
Rule table: `job62_rules_table.md`. Review: `job62_review.md`. The bridge and one-sided rules are gone.
- The pick-up of listed reactions was deleted too, then restored. Live, p_3 citric acid fell 6/11 to 4/11 and failed:
  the dashed step the pick-up adds is an anchor for the KEGG between-modules check. The replay and the review missed it.
- Four optional stages switched off one at a time, live, fast set 8 scored rows, against 113 found and 89 extras:
  second look 113/88, gap search 113/89, open papers 113/89, KEGG split 113/89 (plant g_20 loses 2 solid steps).
  None gains a found step here. Eight rows are too few to delete a stage, so all four stay until a wider test.

## Job 66, Reactome admission (first half merged b733c3e4)
A step an exactly named Reactome pathway gives goes solid though a dashed KEGG copy came first.
Review: `job66_review.md`. The second half, wider KEGG map titles, was dropped: +6 found and +2 extras on the
tuning rows for 38 or more lines. It stays on `slim/fetch-j66`.

## OpenAlex, kept (job 62 part C, `slim/fetch-j62c` not merged)
10 plant rows run with and without it on job 58's code (`C:/t/fast/j62c/{ctl,plants}`), one run each. The rows were picked
because they had changed in the 100-row run, so this shows that something is lost, not how much on average.
- Solid steps 126 with it, 99 without; dashed 294 and 267. Correctness of those steps was not judged.
- Four papers had their full text from OpenAlex. Without it one came from Semantic Scholar and three fell to abstract only
  (row 24: 9 solid steps to 1; row 71: 11 to 6; row 15: 14 to 14).
- Its paper search found one lost paper that no other source had, abstract only. Rows 2, 6 and 12 also lost a readable
  paper that the other sources still found, so its hits seem to move the ranking. Not proved.
Rule was: drop it if nothing is lost. Something is lost, so it stays.

## Checkpoint on 731c340c (jobs 58, 60, 62, 64, 66), run 2026-12-22
Folders `C:/t/fast/ck66/{pb36,set32}`, one run each, against the job 58 baselines.
- pb36 tuning, 23 rows: 405 to 425 of 672 found, 303 to 310 extras, 12 to 13 passing.
  Up: row 14 19 to 32, row 9 28 to 33, rows 8 and 16 +2, rows 1 and 2 +1. Down: row 5 -2, rows 10 and 17 -1; row 10 extras 3 to 17.
- Hold rows, 10: 49 to 50 of 135 found, 78 to 77 extras, 5 passing. The tuning gains do not carry over.
- Row 3 citric acid is back at 6/11 with the pick-up restored.
- 32 scored rows: 204 to 212 of 289 found, 217 to 234 extras, 27 to 28 passing. All from folate (1 to 8, extras 12 to 30)
  and heme (17 to 18, extras 12 to 11). The other found counts are unchanged.

## Job 65, audit of absent steps, and job 67, KEGG map by the name's words in any order (merged)
Reports: `job65_absent_audit.md`, `job67_review.md`. Job 67 replay, 55 rows: only pb36 row 12 changes, 12 to 20 of 28 found, extras 5 to 9.
Live row 12, one run (`C:/t/fast/j67/pb36`): 12 to 23 of 28 found, extras 5 to 13, now passing. It also kept other paper steps, so
part of the gain and of the extras comes from the paper search. The run is on 55911b7e; the reviewer's later one-line condition
does not touch this name. Hold rows not run on this code.

## Job 68, KEGG steps written backwards (merged)
Reports: `job68_result.md`, `job68_review.md`. Live, nine rows, one run each (`C:/t/fast/j68/{pb36,set32}`), on b4838af7. The reviewer's
later condition (a module votes only through the step's own enzyme) leaves the 55-row replay unchanged.
- pb36 found, extras: row 4 15 to 16, 15 to 14; row 5 61 to 60, 34 to 35; row 6 44 to 45, 12 to 11; row 9 33 to 35, 8 to 6;
  row 12 23 to 23, 13 to 12 (against job 67's run); row 18 unchanged at 1/31, 41. Row 5's lost step is written backwards in PathBank.
- Scored rows: s_folate 8 to 7 of 15 and no longer passing (R00943, our error); s_b6 and s_pantothenate unchanged.
- Checkpoint with these rows and job 67's row 12 put in: tuning 439/672 found, 314 extras, 14/23 passing; 32 scored rows
  211/289, 234 extras, 27 passing. An estimate: the other rows were not rerun. Hold rows not run on this code.

## Job 69, KEGG's other names for the pathway's compound (merged d7f0ac65)
Review: `job69_review.md`. "Citric acid cycle" now finds KEGG's citrate cycle module and map. Live row 3, one run (`C:/t/fast/j69/pb36`):
found 6 to 10 of 11, extras 5 to 15. One of the 10 counts only because PathBank writes fumarate and malate backwards: read it as 9.
Of the 10 replayed extras 1 is right, 7 are part reactions of two enzyme complexes, 2 are gluconeogenesis; none is wrong.
The run is on 5ab14915; the reviewer's condition after it (own maps only) leaves the 55-row replay unchanged.
Plant row g_18 of that batch is void: KEGG refused requests (HTTP 403) while it ran.

## Job 70, the same step drawn twice (not merged)
Report and review: `job70_result.md`, `job70_review.md`. First form rejected by the reviewer (unsafe joins). The safe form, replay of 55 rows with
later stages undone: found 654 unchanged, extras 557 to 552, solid steps 1288 to 1273, for +64 -15 lines. Not worth it. See ERRORS A51.

## Checkpoint on d7f0ac65 (jobs 67, 68, 69), run 2026-12-22
Folders `C:/t/fast/ck69/{pb36,set32,plants}`, one run each, against the 731c340c checkpoint.
- pb36 tuning: 425 to 443 of 672 found, 310 to 324 extras, 13 to 14 passing. Rows changed: 3, 4, 5, 6, 9, 12.
- Hold rows: 50 of 135 found, 77 extras, 5 passing, the same totals as before. Three general rules gained nothing there.
- A second development set follows from this: `dev24.txt`, 24 curated PathBank pathways (12 human, 8 E. coli, 4 yeast) picked by a fixed seed
  (`dev_pick.py`), none in pb36 or set32.
- 32 scored rows: 212 to 211 of 289 found, 234 extras, 28 to 27 passing; only folate changed (job 68, R00943).
- Plant rows 18, 27, 39, 84, reached by job 69's rule: solid and dashed counts as without it.

## Second development set, first run (dev24, code d7f0ac65), before anyone read its rows
`C:/t/fast/dev/ck69`, table `dev24_first_run.txt`. 24 rows, one run each: 110 of 300 found (37%), 260 extras, 7 passing.
The hold rows give the same 37%; the tuning rows 66%. So about 37% is what a new pathway name gets on this code.
- 12 rows read a KEGG module or map: 76 of 161 found (47%), 216 extras.
- 12 rows read none: 34 of 139 found (24%), 44 extras. 8 rows kept no paper; the exact name is in no title or abstract.
From here on dev24 is a tuning set. A fresh checkpoint set needs a new seed in `dev_pick.py`.

## Job 71, other names when KEGG has none (merged)
Reports: `job71_result.md`, `job71_review.md`. Live rows, one run each (`C:/t/fast/j71b`), against d7f0ac65:
dev 116 1 to 3 of 8, extras 5 to 3; s_phaseic 1 to 4 of 8, now passing; s_plastoquinol 3 to 4 of 5; s_spermidine 4 of 5, extras 8 to 11;
dev 104, s_sulfate and the controls dev 106 and pb 3 unchanged. Together 6 more found, 1 more extra.
The first form, with the label dropped, gave dev 120 5 to 14 of 30 and extras 5 to 12 (`C:/t/fast/j71`); that part is not merged.
The 72 absent steps on the 12 dev24 rows that read KEGG: class-level reaction only 17, map not read 14, name the scorer misses 10,
gold odd 9, gold reversed 8, second module not read 6, ours wrong way 3, `MAP_CAP` 2, no source 2, reversible 1.

## Job 72, the other modules of the name, and cofactors kept (merged 9c3fdda6)
Reports: `job72_result.md`, `job72_review.md`. Live, one run each: 14 rows on b5623a64 (`C:/t/fast/j72b`), rows 13 and 14 again on the
final code db6ac6cc (`C:/t/fast/j72c`), against d7f0ac65. The other 12 rows were not rerun on db6ac6cc.
- Found, extras: pb4 16 to 17 of 18, 14 to 22; pb7 28 to 30 of 40, 12; pb11 7 to 9 of 19, 4; pb14 32 of 41, 10 to 12;
  dev 124 6 to 11 of 16, 4 to 5, now passing. The other rows and the controls pb32 and s_urea keep their scores. Together 10 more found,
  11 more extra. The 10 extras on pb4 and pb14 come from the search loop, which took another path in these runs.
- All 7 fatty acid reductions on pb18 have their cofactor. pb13 stays 26 of 33, 10 extras; its last step has NADPH once.
- Hold rows not run on this code.

## What each source brings (steps that rest on that source alone, d7f0ac65), found / extra
| set | KEGG map | papers | search loop | Reactome |
|---|---|---|---|---|
| dev24 | 49 / 106 | 17 / 102 | 28 / 32 | 7 / 14 |
| pb36 tuning | 346 / 198 | 27 / 76 | 8 / 21 | 22 / 27 |
An extra is a step PathBank does not have; it can still be a real step. Job 73 sorts the paper ones.

## Third random set, first run (fresh24, code 9c3fdda6 = jobs 71 and 72 in), before anyone read its rows
`C:/t/fast/ck72/fresh24`, table `fresh24_first_run.txt`, seed 20261223 (`fresh_pick.py`). None of its names is in pb36, set32 or dev24. Two entries that are
no pathway names and three citric acid cycle variants were excluded before the run. One run each, no KEGG refusals.
- 96 of 277 found (35%), 212 extras, 7 of 24 passing. dev24's first run gave 37%, the hold rows 37%.
- The sets hold different pathways, so this neither shows nor rules out a gain from jobs 71 and 72 on new names.
- 11 rows ended "abstract only".
- The path rule of job 73, fixed in a script before scoring: 18 of 115 paper-only steps picked, 18 extras removed, 0 found lost. But read by hand,
  about half of the 18 are steps that belong to the pathway (cardiolipin, yeast ubiquinone) with a name that has no id. So it is not proposed.

## Checkpoint on 9c3fdda6 (jobs 71 and 72), run 2026-12-22, usage 26%
Folders `C:/t/fast/ck72/{fresh24,pb36,set32}`, one run each, no KEGG refusals, against the d7f0ac65 checkpoint.
- pb36 tuning: 443 to 448 of 672 found (67%), 324 to 334 extras, 14 of 23 passing. Rows changed: 4, 7, 11, 14.
- Hold rows: 50 of 135 found, 77 extras, 5 of 10 passing. The same totals for the third checkpoint in a row.
- 32 scored rows: 211 to 215 of 289 found, 234 to 237 extras, 27 to 28 passing (phaseic 1 to 4, plastoquinol 3 to 4; spermidine 3 more extras).
- fresh24: 96 of 277, see above.

## Job 74, amounts read off the search loop's equations (merged; usage 26%)
Reports: `job74_result.md`, `job74_review.md`. Live, six rows, one run each on 3f9b41d1 (`C:/t/fast/j74`): dev 110 2 of 6, extras 18 to 16;
dev 117 8 of 12, 9; pb30 3 of 7, 10 to 11; sulfate 4 of 8, 2 to 0; gibberellin 6 of 6, 2; pb34 has no gold. Compounds named with an amount: 31 to 0.
The dev rows are compared with d7f0ac65, the others with 9c3fdda6. The extras move because the loop took another path: the corrected
step text changes its prompt. On pb34 it did not propose episterol -> 5-dehydroepisterol this time; the change did not remove it.

## Job 79, wrong module picks (merged ef354598; replays only, no live run)
Reports: `job79_result.md`, `job79_review.md`. Replays score lower than live runs because some model replies are not cached; compare before with after only.
- fresh24 solid: 83 to 84 found, 197 to 189 extras; dashed 53 to 55, 226 to 222. dev24 unchanged (117, 257). pb36: no module pick changes.
- 205 7/8 to 6/4 (the lost step stays dashed), 213 0/4 to 2/0, 214 5/11 unchanged. s_spermidine 4/11 to 4/10, mostly from two uncached model calls.

## Job 80, dashed steps (nothing built; measured on saved runs)
Report: `job80_result.md` (not reviewed, no code). Making all joining steps solid would add 12 found and 168 extras over the four sets; both ends on solid steps
+8, +71; all held Rhea steps +9, +29; map steps of maps that are not the pathway's own +28, +144. No condition gives as many found as extra on both pairs of sets.

## Job 82, places (merged f9f7c612; replays only, no live run)
Reports: `job82_result.md`, `job82_review.md`. Replays score lower than live runs; compare before with after only.
- Placed steps that agree with PathBank or UniProt: 175 of 225 (78%) to 198 of 236 (84%), over 2015 solid steps of the saved rows. Steps with a place: 385 to 402. About 80% still have none.
- fresh24 solid 83/197 to 83/196, dashed 53/226 to 53/220. dev24 solid unchanged (117/257), dashed 31/344 to 31/339. pb36 and set32 places were checked on saved rows, not fully replayed.

## Job 78, step directions (merged; replays and saved-row simulation only, no live run)
Reports: `job78_result.md`, `job78_review.md`. Replays score lower than live runs; compare before with after only.
- Solid found and extras, change over 106 saved rows: fresh24 +2/-4, dev24 +1/-2, pb36 -2/-7, set32 0/-1, total +1/-14. The final late join was simulated on saved payloads and fully replayed on four rows.
- The two pb36 steps lost are ones PathBank draws backwards. 6 solid steps turned, 18 dashed.

## Job 83, SBML and drawing show the same steps (merged; saved rows, no live run)
Reports: `job83_result.md`, `job83_review.md` (the review is of 72901207; its conditions C1 to C4 are fixed in 71c9f378).
- Steps already agreed in payload, SBML and drawing on all 106 rows. Fixed: false "the paper states it" notes 236 to 0, regulations in the drawing only 171 to 0, steps with no named source 0 (39 solid ones were Rhea only), libsbml unit warnings 6962 to 0.
- No scored step changes. One payload step changes: dev24 107 r13 (nitrite to nitrite) no longer gains an H+ from Rhea.

## Job 81, compound names and ids (merged; replays only, no live run)
Reports: `job81_result.md`, `job81_review.md`. Replays score lower than live runs; compare before with after only.
- 98 saved rows: solid found 863 to 866, solid extra 1022 to 1019; dashed found 301 unchanged, dashed extra 1505 to 1509. No solid step added or removed: three steps already drawn now carry the id that matches. Replayed on the job's first commit; the later id rules move no score on the saved rows.
- Of the 23 right steps scored as missed, at most 10 are the scorer's own. Scorer not changed.

## Job 85, places by EC and from neighbours (merged; saved rows and an 8-row replay, no live run)
Reports: `job85_result.md`, `job85_review.md`. The rules were chosen on these rows, so the agreement figures are upper estimates.
- Solid steps with a place, of 2015 on the saved rows: 401 to 1107. Agreement with PathBank 149/25 (86%) to 459/67 (87%). Places taken from neighbours alone: 303, 134/15 (90%).
- Linked step pairs that share a species in the SBML: 1103 to 1011 of 1366. Drawings are larger, in compartment bands.
- Found and extra unchanged: 8-row replay solid 136/132, dashed 20/124, before and after.

## Job 77, missing KEGG ids (merged; replay of 106 rows made before jobs 78 to 85 were merged, no live run)
Reports: `job77_result.md`, `job77_review.md`. Replays score lower than live runs; compare before with after only.
- 70 new ids, all right by KEGG's own names. Solid found +1 (dev24 117 to 118), solid extra unchanged; dashed found +3, dashed extra +8. No solid step lost.

# From here the target is backed steps that belong to the pathway (product owner, 2026-12-22), on branch slim/loop

## Job 86, GO process tool of the search loop (merged on slim/loop; real UniProt and QuickGO answers, no model run)
Reports: `job86_result.md`, `job86_review.md` (the review is of 981bc517; its five conditions are fixed in 2b93ebd9).
- 61 of 121 lines the tool lists belong to the named pathway, by hand reading over 10 process lookups. All pass the species check. Nothing but the prompt keeps the other half out until the scope rule is built.
- Grounding: an id's equation, not its enzyme's name, must name a compound of the step. 1 of 676 saved id-backed steps loses its id.

## Job 87, steps merge inside the turn (merged on slim/loop; recorded replies of 44 saved runs, no model run)
Reports: `job87_result.md`, `job87_review.md` (the review is of b3b9eb71; fixes in 91ec0c44 and e9d55b40).
- With the stop rule off, old and new give the same 1100 steps, 617 solid, 341 calls, row by row.
- Stop after 4 searches that add nothing (product owner's number; errors, repeats and finder calls that list something new do not count): 1040 steps, 580 solid, 275 calls. It keeps 18 of 37 real steps that the first form lost. Number 6: 33 of 37 with 333 calls. The replies come from the old prompt.

## Job 88, scope rule by code (merged on slim/loop; saved rows and go lists, four rows through the real run(), no model run)
Reports: `job88_result.md`, `job88_review.md` (the review is of bd14869e; its five conditions are done in b932da71).
- 2042 solid steps of 106 saved rows: 16 dashed, by the coder's reading 13 neighbours, 1 real (ergosterol), 2 borderline. 0 PathBank steps lost. 42 rows have no subject compound and are not judged.
- go lists: 23 of 63 off-pathway lines caught, 3 of 60 good ones lost (3 of 26 dashed, over the 1 in 10 limit; two come from the hub limit).
- Known loss: a real step stays dashed when the next step of the route is missing from the file.

## Job 94, a location source or a bare Rhea record is no proof that a step belongs (merged on slim/loop; saved rows recomputed, three rows replayed)
Reports: `job94_result.md`, `job94_review.md` (the review is of d42358f6; its two conditions are in 74feb96d).
- 106 saved rows: 6 solid steps turn dashed, all neighbouring pathways, checked online by the reviewer (five of them; the sixth, s_omega3 r1, by both readers). Known steps found unchanged; extras down 6.

## Job 92, a step from a `go` list must hang on the working file (merged on slim/loop; recorded replies and go lists, no model run)
Reports: `job92_result.md`, `job92_review.md` (the review is of acacc995; its findings are fixed in da65170b, and f529e258 limits the rule to steps only a go list backs, decided by the main session).
- go lists with hand-made links: 45 of 63 off-pathway lines caught (job 88 alone 23), 6 of 38 good ones lost.
- 44 rows of recorded replies: no step changes against job 88. No recorded reply used the go tool, so the first live run is the first real test.

## Job 95, cost per run and a clean stop when the key or credit is refused (merged on slim/loop; offline replays, no model run)
Reports: `job95_result.md`, `job95_review.md` (the review is of fdbd9553; its five conditions are in 7ea100d0, checked by the main session).
- No step changes: three replayed rows gave the same output as base. No backed or covered change to report.
- By name with no key: s_shikimate 0 to 7 steps and a drawing, s_pterin keeps 3 papers where it kept none.
- Cost and token fields follow OpenRouter's documentation. No live reply has been read yet, so the first paid run is the first real test.

## Job 91, the two scores BACKED and COVERED (merged on slim/loop; saved live runs scored, no model run)
Reports: `job91_result.md`, `job91_review.md` (the review is of e398c6be; its four conditions are in 333d6781, checked by the main session).
Script: `slim/tests/set/backed.py`. Baseline to compare every later run with (ck72; dev24 ck69):
| set | BACKED | COVERED solid | COVERED with dashed |
|---|---|---|---|
| set32 | 362/506 (72%) | 215/289 | 239 |
| pb36 tune | 666/826 (81%) | 448/672 | 518 |
| fresh24 | 159/314 (51%) | 96/277 | 115 |
| dev24 | 260/369 (70%) | 110/300 | 127 |
| pb36 hold, totals only | 85/126 (67%) | 50/135 | 91 |
- Smallest change worth trusting: 2 points on set32 and pb36, 3 on fresh24 and dev24, 1 on all four. Give the counts: dashing steps raises the percent.
- BACKED reads about 3.5 points low. Without the PathBank gold as proof of belonging it is 1271 of 2015, not 1447.

## Job 93, the new loop end to end on cached data (no code; recorded replies, no model run)
Report: `job93_result.md`. No separate review: nothing was changed.
- 14 of 14 rows end cleanly on 561b400f; pathway.json, SBML and drawing agree on each.
- Solid steps against 7c5f89a6: 15 lost (by the coder's reading 6 should have stayed, 8 rightly lost, 1 disputed), 1 gained (wrong).
- BACKED 195/299 (65%) to 191/285 (67%); COVERED 131/223 to 134/223. The replies were recorded under older prompts, so this shows no crash, not quality.
- Faults found go to job 96 (cut replies, odd error codes, outages, false "ok") and job 97 (drawing time).

## Job 96, a paid run does not crash, hang or call itself finished when the model or Rhea fails (merged on slim/loop; replays, no model run)
Reports: `job96_result.md`, `job96_review.md` (the review is of 6dd4e55e; its four conditions are in c7412d19, checked by the main session).
- Nine replayed rows on 6dd4e55e (three by the coder, seven by the reviewer, one of them the same) and two on the final code: 0 solid steps lost, 0 gained.
- Rhea took about 39 s per answer on this day: limit per answer now 60 s, 900 s in all per run. Row time limit 5400 s.
- Failed model tries can be billed and are not in the run's cost record: read the balance before and after.

## Job 97, faster drawing (merged on slim/loop; saved pathways drawn again, no model run)
Reports: `job97_result.md`, `job97_review.md` (the review is of 9f7ed9fb; its four conditions are in d66a9a28, checked by the main session).
- Same files as base on every compared pathway; 1.4 to 3.1 times faster on the six final files. pb36/5 296 s to 95 s.

## End-to-end check on the final code (4b12485a, frozen in C:/t/frz-loop1; recorded replies, no model run)
- 14 of 14 rows end cleanly, pathway.json, SBML and drawing agree, 0 solid steps lost or gained against job 93's run. 474 unit tests pass.
