# Round 5, results. 2027-01-01
Judged by `../2026-12-31/STANDARD.md`. Each arm scored as pairs (fix run, base run of slim/loop code on a copy of the fix run's model cache). Arms are kept apart, never averaged. Labels are scripts' from records unless a review is named. Nothing in this round was merged.

## Arm 1, job 424: scorer ortholog route (A239). Code done, not reviewed, not merged
Branch slim/fetch-j424, c07f0899. `tests/set/backed.py` +12 -3, test +7. 806 unit tests pass.
Seven steps gain the species part across six runs, none lost. One of them is unclear (516 r9, another pathway), shown rather than made.
Review: the first Opus reviewer was stopped by model safeguards before a verdict; the relaunch was refused by the auto mode check. Waits on Angad for a review route.
Records: j424_JOB.md, j424_RESULT.md.

## Arm 1b, job 424b: nine KEGG link/ko answers for row 518
Nine live requests, one at a time, no refusal. R11670 and R11672 now backed (right), plus R11661, R11667, R11668 gain the species part. R11665 still "cannot" (needs a compound-to-reaction answer).
Job 423's precision re-read: fix 77.11 against base 77.34 (pairs -0.02, -0.42). Still under base.
Records: j424b_JOB.md, j424b_RESULT.md.

## Arm 2, job 425: loop early stop (A240). No, not merged
Branch slim/fetch-j425, 6ae2eac6. An empty answer no longer counts toward the dry stop. t2pw_slim +7 -6, tests +5 -5.
Dry stops 10 to 2 on two pairs, no gained step wrong. Marks: 1 no (row 501 halves not back), 2 no (share 75.14 to 74.60), 3 no (pieces 37.5 to 38.5), 4 yes.
Records: j425_JOB.md, j425_RESULT.md.

## Job 427: is the backed-share mark fair to additions? No (not reviewed)
All 8 runs of the 423 and 425 pairs rescored on one ruler (job 424's scorer, today's KEGG cache).
| pair | base | fix | change |
|---|---|---|---|
| 423a | 77.65 | 77.62 | -0.03 |
| 423b | 78.78 | 78.36 | -0.42 |
| 425a | 77.65 | 77.03 | -0.61 |
| 425b | 78.78 | 78.22 | -0.56 |
No added step is wrong by its record in any pair. The share falls through right steps the scorer cannot back, repeats, one other-pathway step and unclear steps. Taking out every unbacked addition puts 425a and 425b at or above base (77.71, 78.90).
Correction to "lost none": 423b lost six right backed steps (the early stop, A240), and 423a lost one unclear step that job 423's name-keyed diff missed.
Finding: with a base share near 78%, any addition the scorer cannot fully back lowers the share, however right it is. The mark needs fixing before more code is judged by it. Job 427 suggests: no added step wrong by record, backed count not lower than base on the same pairs, share over judgable steps only or reported with about 1 point of tolerance. STANDARD.md is unchanged: Angad decides.
Caution: the scorer reads whatever KEGG answers are cached, so backed counts for the same run rose by 3 between job 424b's rows and job 427's. Only compare rows scored in the same sitting.
Records: j427_JOB.md, j427_RESULT.md, j427_cat.out.

## Arm 3, jobs 421 and 422: species evidence routes, counted on the 20-step sample (not reviewed)
Count only, no code, no model call. Pass mark: 4 of 20 backed with none wrong.
| route | backs (group A / C) | wrong | result |
|---|---|---|---|
| 1 KEGG organism map | 6 (6 / 0) | 0 | meets the mark, but 2 of the 6 are repeats and group C is 0 of 10 |
| 2 Reactome inferred events | 0 | 0 | no |
| 3 MetaCyc / BioCyc | cannot read (403 browser check on every data page) | - | no |
| 4 UniRef50 + shared InterPro (job 422) | 7 (7 / 0) | 4 | no: homology backs wrong enzymes, as job 405 found |
Group C (a record exists, no KEGG gene of the organism by EC): no route backs a single step. Those steps are mostly reactions of other species or other pathways, so no backing is expected. Route 1's value is the reaction lookup by EC or compound pair in group A (it would need a repeat guard), not species evidence.
Records: j421_JOB.md, j421_RESULT.md.

## Arm 4, job 426: standard set, second 30 rows (526 to 555). The new set is harder; both sets reported apart
List and KEGG key committed before any run (de175b08, cf906063, branch slim/fetch-j426; docs only). Two live runs, w1 and w2, slim/loop code.
| mark | new w1 | new w2 | old b1 | old b2 |
|---|---|---|---|---|
| solid / backed (share) | 278 / 203 (73.0%) | 273 / 199 (72.9%) | 340 / 254 (74.7%) | 344 / 260 (75.6%) |
| found of key | 171 of 212 | 170 of 212 | 155 of 183 | 160 of 183 |
| pieces | 51 | 48 | 39 | 36 |
| largest gap / gaps over two | 4 / 1 | 4 / 1 | 1 / 0 | 1 / 0 |
| title made / failed | 15 / 0 | 16 / 0 | 16 / 1 | 16 / 1 |
The new rows are harder: about 2 points lower on backed share, more pieces, and one gap of 4 in both runs (row 543, a lumped methyl-transfer step). The new list does not replace the old one. From here on every job reports the old 30 and the new 30 apart, never averaged.
Run note: two w2 batches overlapped for about 25 minutes (up to 4 rows at once); rows 540 and 541 were rerun alone. Cost of the 60 runs 0.67; round spend 8.23 of 9.00.
Review (Angad 2027-01-01: merge once reviewed; scope: key built before any run, no row overlaps new30, dev24, fresh24, pb36 or tests/gold): REJECT, not merged. Key built before any run: pass (key written 23:19:02, committed 23:19:26, first run 23:20:12). Overlap: fail. 7 of 30 rows repeat a pathway already used in the same organism: 529 (tests/gold PW012904), 535 and 554 (pb36 row 17; 535 also new30 h01, and 535 is a subset of 554), 537 and 546 (dev24 rows 120 and 114), 527 and 526 (new30 p01 and p06). Cause: the set was checked by name words only, new30 and tests/gold were not checked. Held-out rows, totals only: no name overlap, but one held-out row holds all 4 steps of one new row. The set has been run, so swapping rows now would change it after results were seen; the reviewer suggests reporting the clean 23 rows apart. Angad decides. Job 429 reports the new set on all 30 and on the clean 23 (added before its runs).
Records: j426_JOB.md, j426_RESULT.md.

## Scoring rule (Angad 2027-01-01)
The precision scorer reads whatever KEGG answers are cached, and job 426's scorer made live KEGG requests while scoring because 28 of 30 rows were uncached. A score therefore depends on when it ran. Any two numbers that are compared must come from the same scoring pass: score both runs of a pair together, after both finish.

## Rulings and orders (Angad 2027-01-01)
- Build the KEGG organism map client (route 1 of job 421) as a normal job: job 429, branch slim/fetch-j429, marks fixed in its JOB.md before the run, an Opus review.
- Merge job 426's list after a narrow review (above).
- Still open, Angad's: the backed-share mark (STANDARD.md unchanged until ruled) and how job 424 gets its review.

## Job 428: four-agent debate on the next step (Angad asked for it). Consensus after two rounds
Four Opus 5.5 agents, assigned starting positions (measure first, fix the loop, species evidence, harden and write up), predictions written before reading each other. All four rank the measurement job first in round 2.
Recommendation: job 429 as ordered, then job 430 with no pipeline code: fill the scorer's missing KEGG answers once and freeze a hashed snapshot, replay b1, b2, w1, w2 from their own caches as an A/A null, score everything twice offline from the snapshot (old 30, clean 23 and 7 repeat rows apart), and count job 429's remaining dashed steps from the same snapshot. Job 430's frozen readings then pick the next job: one more species build, job 425, or the write-up, by thresholds fixed in advance.
Dissent: whether 430 starts beside 429 or after it; B would still merge job 425 on a recorded early-stop loss; the stop bar for another build is 10 backed per pair above the floor (C, D) or 5 (A).
Cost if wrong: about 0.02 spend and one job of delay. Cheapest test: replay b1 alone and score it with its replay in one pass.
Records: debate/CONSENSUS.md, debate/BRIEF.md, POSITIONS.md, r1_*.md, r2_*.md.

## Angad rules the precision mark; the measurement fix (job 430) and job 431 start
- STANDARD.md (2c4e17b7): precision mark is job 427's version; unjudgeable count beside every share; cache-replay pairs and fixed-answer scoring written as the rule.
- Job 430 (running, slim/fetch-j430): scorer change and one frozen-cache rescore of jobs 423, 424, 425, 426. Brief j430_JOB.md.
- Job 429 (KEGG organism map client): NO at mark 1, pair runs not started. In a replay of 12 sample rows it backed one wrong step (504 r4 by R09737, a ubiquinone reaction; two ECs, no compound ids) and 0 of the 4 right sample steps (the fresh run already held their reactions on database steps). Opus review of the verdict running. j429_RESULT.md.
- Job 428 round 3 (debate/CONSENSUS_R3.md): species evidence closed on today's sources; job 425 closed NO on connectivity; next job 431, an A/A replay at 0 spend (running); job 423 goes to review only if job 430's frozen pair report shows 0 wrong, pair a not below base and only the six named losses in pair b. Open for Angad: whether a right step lost to the early stop counts as a loss named with a reason. The consensus will be checked against job 430's figures before anything is acted on.
- Job 429 review (Opus): CONFIRM NO. The wrong back (504 r4 by R09737) is real and comes from the brief (EC alone when no compound has a KEGG id, copied from job 421's route; job 421 removed R09737 by hand), not from a code bug. The coder reran rows on a copy of the model cache (87 of 558 model calls live) rather than replaying saved runs, but the wrong back would happen on the saved run too. Unit tests on a24c9b33: 809 pass. Nothing merged. ERRORS A241. Open for Angad: should a step be backed by EC alone when none of its compounds has a KEGG id (no drops the wrong step and the right 513 r5)?

## Job 430: the measurement fix. All three marks pass; under Opus review, not merged yet
Branch slim/fetch-j430, 3cde8d39. New slim/tests/set/backed_pass.py (+235), backed.py +8 -63 (322 lines), tests/unit +67; t2pw_slim 0. `--prefetch` or `--frozen DIR`, `--pair BASE FIX`. Every share prints as backed/judgeable (%), unjudgeable N, solid N. 811 unit tests pass.
Frozen pass: 12 runs with each scorer, 0 live requests, 0 missed answers, pass 1 equals pass 2 on every row. Frozen copy C:/t/slimfetch/j430/frozen/http; answer hash ecd7606787d70f0b (slim/loop scorer), 91cb1a640e1f3d13 (job 424's).
Every pair's base made 0 live model calls.
| pair | backed, slim/loop scorer | backed, job 424's scorer |
|---|---|---|
| 423a | 254 to 255 | 264 to 268 |
| 423b | 260 to 255 | 271 to 269 |
| 425a | 254 to 255 | 264 to 265 |
| 425b | 260 to 262 | 271 to 273 |
No added step is wrong by its own record in any pair.

### Which failed jobs pass under the fixed measurement
- Job 425: passes precision now (backed +1 and +2 on both scorers, 0 wrong). Still fails connectivity (pieces 37.5 to 38.5), which the scorer does not touch. So job 425 still fails.
- Job 423: pair a passes. Pair b's backed count falls (260 to 255; 271 to 269), and the only backed steps lost are six right steps (501 R07889, R07890, R07893, R07894, R07897, R07898) that the fix run's loop dropped after stopping early (A240). Whether that counts as "named with a reason" decides it: read as a reason, job 423 passes all three marks; read as a loss, it fails. Angad's reading. Also for Angad: 423a's added R05759 (jasmonic acid to methyl jasmonate) is labelled unclear because its own KEGG record sits on the jasmonate map; ruled another pathway, 423a would fail condition 1.
- Job 424 (the scorer's ortholog route): passes. 133 step rows go from cannot to pass on part b, none lost, none wrong; 10 to 14 fewer unjudgeable steps a run. Still needs an Opus review before merge (Angad's open question).
- Job 426 (a set, not a change): the pair conditions do not apply. Judgeable share new 82% and 83% against old 83% and 86% (slim/loop scorer); clean 23 at 82 to 83%, the 7 repeat rows 78% and 85%: the repeats do not explain the gap. Its merge was rejected for the row overlap, which the measurement does not change.
- Job 429: still fails (a wrong step backed, A241); the measurement does not change a wrong step.
Debate check: CONSENSUS_R3.md checked against these figures; nothing it relied on moved.
- Job 430 MERGED into slim/loop (3e62a57f, from cd3e3b71) after Opus review: approved with two conditions (row hashes depended on row order: dropped, pass-end hash kept; held-out rows could print under --pair --hold or a failed prefetch: now totals only), both re-checked and approved. 812 unit tests pass on the merged tree, 0 survivors. From here every score uses backed.py --prefetch or --frozen, and every comparison --pair.

## Job 431: A/A replay. The pair design has no floor of its own: every mark passes (not reviewed; spot-checked by the main session)
slim/loop pipeline code (frz-7803b) replayed on copies of gemma@b1's and gemma@w1's finished model caches. 60 of 60 rows made 0 live model calls. Solid step sets identical in 30 of 30 old rows and 30 of 30 new rows (clean 23 and the 7 repeats all identical). Scored with the merged scorer from job 430's frozen copy, twice: 1103 answers, 0 missed, pass hash c2f247d3e5a5f467 both times.
| set | original | replay |
|---|---|---|
| old 30 (b1, a1) | 254/305 (83%), unjudgeable 35, solid 340 | same |
| new 30 (w1, aw1) | 203/248 (82%), unjudgeable 30, solid 278 | same |
| clean 23 | 152/183, unjudgeable 26, solid 209 | same |
| 7 repeat rows | 51/65, unjudgeable 4, solid 69 | same |
So in a cache-replay pair, any difference is the change: job 423 pair a's +1 backed and job 425's +1 and +2 are real, not noise. The A/A says nothing about comparing two different sets (old against new), which remain separate live runs.
Debate check: the A/A floor is 0, under both stop bars the debaters named (5 or 10); nothing in CONSENSUS_R3.md moves. Next by the consensus: job 423 to review if Angad reads the early-stop loss as a named reason; otherwise the write-up.

## Job 432: connectivity with place, count only. Most breaks are about place (reviewed, APPROVE)
Saved runs only (gemma@b1, b2, w1, w2, made on frz-7803b). No pipeline change, no new run, no model call. Script by slim-coder (scratch, 288 lines).
`mol` = pieces() as the page counts it; `sbml` = molecule plus place, with sbml.py's home() rule and solid transports as joins, checked against
each pathway.sbml (agree 29/29, 29/29, 30/30, 30/30). Breaks = sbml - 1, split into place breaks (sbml - mol) and molecule breaks (mol - 1).
| run | mol / sbml | place vs molecule breaks | place share | page "all joined" but SBML split |
|---|---|---|---|---|
| b1 (29) | 39 / 95 | 56 vs 10 | 85% | 14 of 22 |
| b2 (29) | 36 / 88 | 52 vs 7 | 88% | 16 of 24 |
| w1 (30) | 48 / 90 | 42 vs 18 | 70% (clean 23: 68%, repeat 7: 72%) | 6 of 18 |
| w2 (30) | 47 / 92 | 45 vs 17 | 73% (clean 23: 70%, repeat 7: 76%) | 7 of 18 |
Place causes (no place, membrane, two places, dashed transport): b1 46, 2, 5, 3; b2 42, 3, 5, 2; w1 31, 7, 4, 0; w2 36, 7, 2, 0.
Molecule causes (dashed step, two names, other, none found): b1 9, 0, 1, 0; b2 7, 0, 0, 0; w1 15, 0, 3, 0; w2 14, 0, 2, 1.
What-ifs, upper bounds: unplaced steps take their neighbours' agreed place: pieces 95, 88, 90, 92 to 74, 67, 64, 66, with 20, 23, 23, 24 joins no
record supports. Membrane steps' molecules in the space beside: to 93, 85, 85, 87 (2, 3, 5, 5 unsupported).
Checks: 6 rows by hand by the coder (b1), 6 by the main session (w1 534, 531, 540, 548; w2 553, 530), the same 6 recounted by a fresh Opus reviewer: all agree.
Answer: location, in every run, by 70% to 88%. Next job by the counts: store the enzyme's place apart from its molecules' places. Caveat: the
biggest place cause is a step with no place (74% to 82% of place breaks), and the place that would join is almost never recorded, so that job
must not invent places. Reviewer's note, for Angad: if a place that comes only from an enzyme annotation were kept on the enzyme and not on its
molecules, pieces would fall near the molecule floor (b1 46, b2 39, w1 51, w2 50). Not built.
Records: j432_JOB.md, j432_RESULT.md, j432_VERDICT.md.

## Job 433: two location rules for molecules, scored against today. B supported, with a condition (reviewed; not merged)
Branches (pushed, not merged): slim/fetch-j433 8d0e9bc1 (shared: one rule in out/where.py for SBML, drawing and the page's pieces; t2pw_slim
+119 -49, tests +46), slim/fetch-j433a f0ed05be (+5 -2, tests +19), slim/fetch-j433b ce496235 (+17 -2, tests +26 -4). Unit tests 816, 818, 819 pass.
Outputs rewritten from the saved pathway.json of b1, b2, w1, w2; no model call. The shared commit writes byte-identical SBML to slim/loop in 120 of 120 rows.
A: a molecule keeps its step's place only from a paper or a Reactome record's molecules. B: a molecule of an unplaced step points to the one
place the placed steps have it; crossings count as breaks.
| run | SBML pieces today / A / B | crossings B | link molecules with a place today / A / B |
|---|---|---|---|
| b1 | 95 / 51 / 59 | 4 | 64% / 11% / 72% |
| b2 | 88 / 44 / 54 | 3 | 65% / 9% / 73% |
| w1 (clean 23; 7 repeats) | 90 / 54 / 62 (54/37/38; 36/17/24) | 1 (0; 1) | 53% / 3% / 59% |
| w2 (clean 23; 7 repeats) | 92 / 53 / 62 (56/36/39; 36/17/23) | 2 (1; 1) | 58% / 3% / 65% |
Both: 0 solid steps lost or gained, 0 rows page joined but SBML split (slim/loop: 14, 16, 6, 7), 0 rows SBML and drawing disagree, 0 invalid SBML.
A fails the molecule-place mark in every run (about 10% of steps have a paper or Reactome place). B passes all six marks in all four runs.
Review (fresh Opus): shared APPROVE; A correct, not supported; B APPROVE WITH CONDITIONS: B ignores the step's own enzyme records and points
about 9, 11, 5, 5 molecules into a place a record contradicts (3 of 5 checked). Fix proposed, not built. The shared commit also changes 6 of
120 drawings (a membrane part drawn in its organelle, as the SBML already does).
Breaks left under B (b1/b2/w1/w2): dashed step 9/7/15/14, no place 7/6/2/4, two real places 5/5/4/2, membrane 1/3/7/7, crossing 4/3/1/2,
dashed transport 3/1/0/0, other 1/0/3/2, no step 0/0/0/1.
Records: j433_JOB.md, j433_RESULT.md, j433_VERDICT.md.

## Job 433 part 2: rule B with the reviewer's fix, MERGED (97bb4f36, Angad approved 2027-01-02)
Fix (ac0dcbcb, t2pw_slim +9 -2, tests +14): B no longer points a molecule when the step's own recorded_places name known places and none is
that place, a part of it or the organelle around it. Rescored today, B and B2 in one pass on the saved b1, b2, w1, w2.
| run | SBML pieces with crossings, today / B / B2 | crossings B2 | link molecules with a place, today / B2 |
|---|---|---|---|
| b1 | 95 / 59 / 64 | 4 | 64% / 71% |
| b2 | 88 / 54 / 60 | 2 | 65% / 71% |
| w1 (clean 23; 7 repeats) | 90 / 62 / 66 (54/38/39; 36/24/27) | 0 | 53% / 58% |
| w2 (clean 23; 7 repeats) | 92 / 62 / 66 (56/39/39; 36/23/27) | 1 | 58% / 64% |
All six marks pass in all four runs: 0 solid steps lost or gained, 0 rows page joined but SBML split, 0 rows SBML and drawing disagree, 0 invalid
SBML. Pointers against the step's record: 0 (B had 9, 11, 6, 5 on link pairs). B2 undoes 4 to 6 of B's joins a run (rows 412, 502, 509, 519; 527, 530, 554).
Breaks left under B2 (b1/b2/w1/w2): dashed step 9/7/15/14, no place 12/12/7/9, membrane 1/3/7/7, two real places 5/5/4/2, crossing 4/2/0/1,
dashed transport 3/2/0/0, other 1/0/3/2, no step 0/0/0/1.
Fresh Opus review: APPROVE FOR MERGE; own recount matches; non-blocking: render.py merges identical steps by a key that ignores each molecule's
place (0 saved rows, two-line fix), a record naming only a place places.py does not know does not stop a pointer, w1 530 trichome_plastids not
folded into plastid. Merged into slim/loop with the shared part; rule A not merged. 820 unit tests pass on the merged tree, 0 survivors.
Records: j433_JOB2.md, j433_RESULT.md (Part 2), j433_VERDICT2.md. ERRORS A205 updated.

## Jobs 434, 436, 437: retrieval, places and missed key steps, counted (Angad 2027-01-02: "get all those going", "try our search yourself"). Count only, not reviewed
### Job 434: is search the short fall? No, not mainly
Live PubMed and Europe PMC through slim's own code, 568 requests, no model call. Right paper = title and abstract name both molecules and an enzyme (script rule).
- Name search, job 237's 28 rows: 0 of 28 right papers inside the judged 30 today, and not returned at all (other wording, or past 500 of
  hundreds to tens of thousands of matches). PubMed's default order is newest first (35 of 39 lists). sort=relevance brings 2 of 28; organism as
  ranking 0. No change meets the mark (5 rows).
- Gap search, 45 dashed-step breaks under rule B: right paper inside the judged 5 for 14 (species query), 23 to 24 with today's any-species
  fallback; 21 of 45 have no right paper anywhere. Keeping the source's rank and body-text search push right papers out. Organism as ranking
  meets the mark on paper (+10) but today's fallback already covers most of it; not built (the gain needs a model-call measurement).
### Job 436: what still has no place. UniProt states none or several
Steps with no place (b1/b2/w1/w2 clean): 122/120/101/89; 75%/73%/61%/56% have an enzyme with no own UniProt id, and the EC's reviewed entries
state no location or several. Link molecules still not stated after rule B: nearly all belong to an unplaced step with no placed step anywhere.
Written places, 57 sampled: 33 of 34 decided agree, 1 part of, 0 disagree, 23 cannot tell (UniProt-sourced agreement is circular; 12 decided
from independent sources). 12 closed place ideas listed. Suggests: no more UniProt place work; a new place source would be needed.
### Job 437: key steps missed in the new 30 (w1 171, w2 170 of 212)
Small misses (1 or 2 in a row): 19 per run, 18 of 19 present but dashed (about half dashed because only the KEGG pathway record lists them).
Whole stages: 22 and 23 steps, in two rows only (542 avermectin: all 16 steps dashed, abstract-only papers; 543 reductive acetyl-CoA: 6 or 7
of 7, the only steps no paper names). Scorer misses: 0.
Records: j434_RESULT.md, j436_RESULT.md, j437_RESULT.md (and their JOB files).
### Job 435: can a source fill the breaks left by a dashed step? Mostly no; build mark not met (count only, not reviewed)
46 breaks (45 dashed-step, 1 no-step) in b1/b2/w1/w2 under rule B. Cache KEGG only, 77 live Rhea and Reactome requests, no model call.
Labels (AI reading of records): A closable today 5; B a record but no species evidence 21; C record and species evidence but the join rule
rejects it 2; D no matching record 14 (9 are lumps of two or three steps); E the step looks wrong or from another pathway 4.
Dashing rules: KEGG module step with no gene 17, KEGG map step not sure 8, paper-only with no record 16, join of two known compounds 2, other 2.
lookup/rhea.py never asks Rhea about a dashed step; lifting that for "no gene" steps would close 2 of 46. Mark (A at least 10, E 0) not met: nothing built.
Records: j435_JOB.md, j435_RESULT.md.
