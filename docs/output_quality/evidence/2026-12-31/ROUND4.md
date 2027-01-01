# Round 4 (extraction), results that rest on saved files. 2026-12-31
Judged by `STANDARD.md` (precision, then connectivity, then coverage). Labels are scripts' unless a review is named.

## Prompt extract-4 against extract-3 (job 403): no
Gemma on 24 cached papers (A1-A12, B1-B12), `C:/t/r4/bench.py`, solid steps of the paper, three runs a side (each its own cache):
| | run 1 | run 2 | run 3 | mean |
|---|---|---|---|---|
| extract-3 (A + B) | 52 | 51 | 53 | 52.0 |
| extract-4 (A + B) | 56 | 52 | 55 | 54.3 |
+2.3 on the mean, against job 403's mark of +4. The prompt stays at extract-3. Precision of these steps was not scored. Not reviewed.

## Models on the same 24 papers (extraction only): runs and cost
| arm | runs | solid steps per run (A + B) | cost per run (24 papers) |
|---|---|---|---|
| Gemma (google/gemma-4-31b-it) | 3 | 52, 51, 53 | $0.08 to $0.09 |
| Haiku 5.5 | 2 | 53, 58 | $0.14 |
| Qwen (qwen4-35b-a3b) | 2 | 64, 62 | $0.09 |
| Sonnet 5.5 | 1, A only | 33 (Gemma A: 36, 35, 36) | $1.24 for 12 papers |
| DeepSeek v4.1 flash | 1, 6 papers of A | 13 | $0.43, very long replies |
Sonnet was held for cost after its A run. Qwen is the only arm above Gemma's spread on extraction.

## Qwen against Gemma in whole runs (job 414): no
Standard set, 30 rows (25 for figures against the KEGG key), two runs a side, same package (merge 123287ad), each run its own model cache. Record `C:/t/slimfetch/j414/RESULT.md`, scripts only, not reviewed.
| Mark | Gemma (o1, o2) | Qwen (std1, std2) | Result |
|---|---|---|---|
| Precision: backed share | 75.1, 76.7 (mean 75.9) | 74.5, 73.2 (mean 73.8) | **no**: 6 solid steps fail in both Qwen runs and neither Gemma run (503, 504, 411, three in 403), all on part c |
| Connectivity: title made in both Gemma runs and neither Qwen run; pieces | 0 rows; 39, 37 | 0 rows; 41, 37 (38.5 like for like) | **no** on pieces, by 0.5 to 1 |
| Gap measure (key path between adjacent main-chain compounds): largest gap; gaps over two | 1, 1; 0, 0 | 1, 2; 0, 0 | no gap of 3 or more on either side. Qwen's largest is a lumped step of 2 in one run. Weak test: 32 to 49 adjacent pairs per run cannot be joined by the key at all |
| Coverage (number only), found of 183 | 162, 156 | 153, 157 | |
Also: paper-backed steps Gemma 34, 33, Qwen 36, 37; cost per pathway about 9% lower for Qwen; failed runs Gemma 1, 1, Qwen 0, 1. The precision gap (2.1 points) has overlapping ranges on two runs a side. Gemma stays.

## Obvious gaps (round 4 track 3, job 414 part 2): closed
Answer steps absent from the pathway while the run received an unused KEGG record of that reaction: 6 (o1) and 8 (o2), against a mark of 10 in both runs. All one cause, "answered, nothing took it". In both runs: 503 R10708, 519 R04464, 522 R11372. No build.

## Safety stops this round
- The review of job 413 (step 4 scores of the checker) was stopped by a safety check before it wrote a verdict. Left stopped, not retried.
- One of the main session's own replies was stopped mid-way while recording the corrected standard. The edits had landed; the unfinished commit was made afterwards. Nothing in it was redone or reworded.
- The review of job 416 (why pathways arrive in pieces) was stopped by a safety check before it wrote anything. Left stopped, not retried. Job 416 stands unreviewed.
- A reply of the main session was stopped while it read the KEGG frame's gene-test code for row 501 by hand. Left stopped; that reading was not redone.

## Row 501 by hand (o1), before the stop
Seen in the saved run, not reviewed: the dashed core steps are paper steps with an EC (r2, r3, r5; r3 repeats the solid KEGG step r10 under another compound name) and KEGG module steps with a partial EC (r13 R07887 at 6.2.1.-, r23 R07902). The cache links R07887 to KO K10526, and lists Arabidopsis genes for K10526, yet r13 is dashed as having no gene for EC 6.2.1.-. Records `C:/t/slimfetch/hand501/`.

## Title molecule not made (job 418): count, not reviewed
2 saved runs (o1, o2), 30 rows. Not made solid in 13 and 12 rows. Causes o1/o2: made only by a dashed step 4/1; another form made 1/0; no title molecule resolved, but the key's end product is made solid 6/9; no making step 2/2 (rows 401 and 412, no key). Most of the shortfall is the title name being a class or process name, not a missing step. No build. Records `C:/t/slimfetch/j418/`.

## Why pathways arrive in pieces (job 416): count, not reviewed
2 saved runs (gemma@o1, o2, code 123287ad), 30 standard rows, no model call. Records `pieces/`.
- Pieces 40 and 38 (the package's own rule, reproduces job 414). Extra pieces 10 and 8, in 7 and 6 rows.
- Cause of all 18 extra pieces: a dashed or faded step is what would join them (14 by one step, 4 by a chain). One molecule under two entries, a missing id and a dropped step: 0.
- Larger: 451 of 864 and 453 of 852 non-side compounds are in no solid step; 435 per run sit only in dashed steps. A step makes the title molecule in 17 and 18 of 30 rows.
- Not known: whether the joining dashed steps are right (the review that would have labelled them was stopped).

## Homology to other species (job 405, branch slim/fetch-j89's route): closed
Saved runs: 100 plant (p3) and 11 r4 rows. 695 UniProt requests, no model call. Record `C:/t/slimfetch/j405/RESULT.md`. Not reviewed.
- How often it fires: the old route passes 0 of 1,423 possible steps (one apparent pass was the same species under a strain id).
- How often it would be right: of entries found by subfamily alone for 150 supported steps, 99 right, 19 wrong, 14 cannot tell (83.9% of right+wrong; mark 85%).
- Gaps it could fill: on 57% of 560 units, 70 steps found, 52 of them already reachable by the direct EC route, 10 would add a wrong enzyme, 8 cannot be told.
By the standard it fails on precision: it adds wrong enzymes and finds nothing the direct route does not. Not built.

## Strict JSON schema for the extract prompt (job 415): no, not merged
24 saved papers, 2 runs a side, separate caches, Gemma on OpenRouter (accepted json_schema, 0 refusals in 48 runs). Branch slim/fetch-j415, 3783d9d0, +48 -7, 807 unit tests pass. Records `papers/j415_*`.
- Precision (solid over paper steps) 0.3055 old against 0.3015 new: fail. Solid steps 55.0 against 53.5: fail. Both inside the old runs' own spread (0.297 to 0.314; 52 to 58).
- One side empty 4 and 5 down to 0 and 0: pass. Cost 0.84 times old: pass.
- Quote not in text rose 22, 24 to 31, 34; participant not in text 8, 12 to 16, 17. Cause not tested.
Not reviewed: it fails its own marks and nothing is merged.

## Why compounds sit only in dashed steps (job 417): count, not reviewed
2 saved runs (o1, o2), 29 rows with data, no model call. Records `pieces/j417_*`.
- 379 and 368 dashed steps hold the 435 dashed-only compounds. Largest groups: paper states it and no database lists it in any species 111 and 98 steps; a record exists but the organism has no gene for it about 115 (the cached KEGG answer confirms the absence in 100 of 100 checked); a KEGG record from another, bigger map 43 and 42.
- Species-listing rule (own map or module record plus an organism gene by EC or KO): 5 steps solid per run, joins 2 of 10 and 2 of 8 extra pieces. Mark no. The cache holds no organism-map reaction list and no PlantCyc, PathBank or MetaCyc record on any dashed step.
- The five: 501 R07887, 515 R10478, R10480, 518 R11671, R11673, labelled right from the KEGG record only. R07887 is the case found by hand: a KO gene exists, the EC is partial.
- Next (job 419): of the paper-only steps, 85 and 74 have a main compound with no ChEBI or KEGG id.

## Name lookup for paper-only steps (job 419): no
2 saved runs, 29 rows, no model call. Records `pieces/j419_*`. Of 89 and 83 no-id main compounds, the runs had tried 87 and 83 already. A rescue lookup (ChEBI exact name, KEGG find/compound, normal forms, stereo dropped) finds 3 of 114 distinct names. Steps that gain a Rhea or KEGG record: 0 and 1 (516 r6, real but the degradation direction, another pathway). The names are mostly not single molecules.

## Safety stops, later the same night
- A reply of the main session was stopped while it prepared job 420 (the UniProt gene route for steps whose organism has no KEGG gene). Left stopped; job 420 not started, by the main session or a coder. Three of the night's stops fell on species-gene checks (job 416 review, row 501 code reading, job 420).

## Partial EC takes the ortholog route in the frame (job 423): no, not merged
The frame's gene test used KEGG's ortholog groups only for a module step with no EC at all, so a partial EC (6.2.1.-) found no gene and the step was drawn dashed (ERRORS.md A238). Branch slim/fetch-j423, 0030cc2c, +2 -2 in t2pw_slim, 0 in tests, 805 unit tests pass. Records `pieces/j423_*`. Scripts only, not reviewed: it fails its own precision mark and nothing is merged.
Runs: 30 standard rows. The first reruns drifted from o1 and o2 (row 502 found 3 papers where o1 had 0), so the base was rerun on copies of the fix runs' model caches: b1 and b2 made 0 live model calls, and each pair differs only where the fix changed the state.
- Steps that become solid, pair 1 (k1 against b1): 5 up, 0 down. 501 R07887; 518 R11665, R11670, R11672 (module M00837, partial EC, smw has KO genes); 501 R05759 (methyl jasmonate, a knock-on of the search loop, past the title product).
- Pair 2 (k2 against b2): the same four up; 501 loses the six split beta-oxidation halves (R07889/R07890 and its two repeats), all right. With r5 solid the search loop made 6 calls, proposed 0 and stopped; the base made 13 calls and proposed 14. Reproduced 3 of 3 from o2's cache (ERRORS.md A240).
| Mark | base b1, b2 | fix k1, k2 | Result |
|---|---|---|---|
| Precision: backed share | 74.7, 75.6 (mean 75.14) | 74.1, 74.6 (mean 74.34) | **no** |
| Connectivity: pieces; title rows lost | 39, 36; | 36, 35; 0 | pass |
| Gap measure: largest gap; gaps over two | 1, 1; 0, 0 | 1, 1; 0, 0 | pass |
| Coverage (number only), found of 183 | 155, 160 | 159, 164 | |
Why precision falls: the three 518 steps are "cannot" on the scorer's species part, which tests genes by complete EC only (ERRORS.md A239); the pipeline's own ortholog check finds smw genes for all three from the cache. And pair 2 loses six backed steps to the loop's early stop. No newly solid step is wrong by its record.
- Job 417's "record exists, organism has no gene" count (115, 117) is void: its partial-EC steps were judged by EC only. Recounted with the cached KO route: **114 (o1) and 117 (o2)**; 6 and 9 of these cannot be tested at all (no KO and no complete EC, or no code or id), so a firm no-gene holds for 108 and 108. Only 501 R07887 gains a gene. Job 417's other KO finds (515, 518) are map steps, which this change does not touch.
- Cost $0.18 for six rerun arms. Usage 3%.
Open for a ruling: whether the scorer should test orthologs for a step with no complete EC (A239). If those three counted as backed, the shares would read 75.0 and 75.4 (mean 75.2 against 75.14): pair 1 up, pair 2 still down by the loop. That is a reading, not a mark.
