# Rounds after the handoff, 2026-12-23

One section per round. Every score is from the same scorer (`e988a64c`), on replays of the 113 saved runs. No model calls.

## Round 1: `e093d124` to `e988a64c`

| Job | Change |
|---|---|
| 126 | A step with no database record is dashed and stays out of the SBML (product owner ruling) |
| 129 | A paper step stays solid when a KEGG reaction joins the same compounds and the organism has the gene |
| 130 | One name per compound in a step, and the enzyme follows the record the molecules came from |
| 131 | A renamed species is found through NCBI |
| 133 | A KEGG step names only enzymes the organism has |
| 134 | Request spacing holds across processes |
| 135 | "A + B" is read as two molecules |
| 136 | An outage is reported as an outage, not as "nothing found" |
| 138 | One KEGG limit for the whole machine, refusals waited out, answers shared between batches |

| Set | Backed before | Backed after | Covered before | Covered after | Covered, dashed counted |
|---|---|---|---|---|---|
| set32 | 329/455 (72%) | 316/357 (89%) | 207/280 | 198/280 (71%) | 228, no change |
| fresh24 | 149/276 (54%) | 134/181 (74%) | 103/277 | 90/277 (32%) | 125, no change |
| dev24 | 264/369 (72%) | 252/290 (87%) | 123/300 | 122/300 (41%) | 139, no change |
| pb36 | 614/746 (82%) | 606/678 (89%) | 396/593 | 393/593 (66%) | 454, no change |
| **Open sets** | **1356/1846 (73%)** | **1308/1506 (87%)** | **829/1450 (57%)** | **803/1450 (55%)** | **946 (65%), no change** |
| hold, totals only | 85/116 (73%) | 80/95 (84%) | 49/135 | 47/135 (35%) | 91, no change |

- The gain in backed comes from dashing, not from new steps: 340 fewer solid steps, 48 of them backed by the scorer. The number of known steps drawn, solid or dashed, is the same in every set.
- Backed is partly circular for job 129's steps: the same kind of KEGG record keeps the step solid and scores it. The hand check of round 1 is the independent figure.
- All 113 rows replayed with no crash and no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows.
- Not shown by a replay: the effect of job 133 on paper searches. It needs a live run.

### KEGG

- Refusals have stopped for code from `e988a64c` on. Live check at 16:23: 4 processes, 48 of 48 requests answered, 0.5 s apart.
- Older trees are outside the limit, also the model comparison's. The change for it is in `C:/t/slimfetch/j138/COMPARISON.md`.
- Known weak spot: if the state file in `~/.t2pw-slim/limit` stays locked for seconds, requests go out unpaced.

### Left out or parked

- Job 132 (KEGG ids from PathBank rows): 53 lines and a PathBank login for 5 more solid steps, none of them known, scores unchanged.
- Job 128 (KEGG map tool): stopped by a safety filter before any edit. Nothing was built.

### Hand check of round 1

60 random solid steps on `e988a64c`, each read against its database record: 51 right, 8 wrong, 1 unclear (85%, 95% range 74% to 92%).
The check before gave 72% (58% to 83%). The ranges overlap, so a gain is likely but not proved. Details in `HAND_CHECK_3.md`.

## Round 2: job 137, `8593f46e`

A compound's name finds the right ChEBI entry, and an outage in the join check is reported.

| | Before (`e988a64c`) | After |
|---|---|---|
| Backed, open sets | 1308/1506 (87%) | 1306/1508 (87%) |
| Covered, open sets | 803/1450 (55%) | 803/1450 (55%) |
| Hold, totals only | 80/95 backed, 47/135 covered | the same |

- The scores do not show the gain. Checked by hand: 18 compounds gain an id, all right, and none changes to a wrong one.
- Solid steps: 2 wrong heme steps replaced by the right ones, 4 real steps added, 2 duplicates folded. The scorer counts 3 of the 4 as outside
  the row's pathway (the two fucose steps in dev24/108, the glutamate step in set32 ketone) and cannot tell on the fourth (pb36/26).
  Fucose to GDP-fucose does fit dev24/108, Nucleotide Sugars Metabolism, so the scorer looks too strict there. Not checked further.
- The replay ran before the review's last fix. The one saved row that fix can touch (fresh24/214) was replayed again on the final code.
- 113 rows, no crash, no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows.

## Why known steps are missed (measured on `e988a64c`, no code change)

803 of 1450 known steps are solid, 143 are only dashed and 504 are absent.

| Dashed because | Steps | | Absent because | Steps |
|---|---|---|---|---|
| the KEGG map is not the pathway's own, gene present | 53 | | only one side's compounds are in the file | 172 |
| own map, no gene or no EC | 31 | | nothing in the run touched it | 137 |
| no database record (job 126) | 14 | | record fetched, then dropped | 91 |
| a KEGG join between two steps | 12 | | in the file, reversed or another identity | 75 |
| all other reasons | 33 | | both compounds there, never proposed | 29 |

- Adding every reaction with a gene on the maps we read finds 57 known steps and 1814 others. Completing modules finds 10 and adds 281. Both rejected.
- Closed, not built: make an other-map step solid when both main compounds are already in solid steps. 23 known steps gained, 10 others added
  (3 fail the scorer). 15 of the 23 come from one KEGG map, and it loosens the ruling of 2026-12-20. See ERRORS A133.
- What is left mostly needs the model to search better.

## Round 3: job 140, measured and not built

UniProt's direction for solid steps: it agrees with 317 of 1302, opposes 10, and is silent, two-way or unmatched for the rest. Turning the 10 would be 5 right,
2 wrong and 3 unclear, with no change in covered. UniProt's direction field is itself reversed in at least 3 entries.

Of the 48 known steps we hold solid the other way round, UniProt settles 16: 14 are faults of the known list and 2 are ours. So covered is a little understated.

## Why the search loop ends (103 open rows, saved replies, `8593f46e`)

| End | Loops | Calls left of 40, median | Loops with loose ends in the finished file |
|---|---|---|---|
| the model says done | 72 | 34 | 70 |
| 6 searches in a row add nothing | 13 | 32 | 11 |
| 4 repeated calls in a row | 11 | 36 | 11 |
| no saved reply left (replay only, the same 6 rows in every replay) | 6 | 40 | 6 |
| bad replies | 1 | 32 | 1 |

The loop uses about 6 of its 40 calls. Job 141 tries one more turn after the first "done" when loose ends and calls are left.

## Job 142: which check drops the 91 known steps whose record was fetched (measured on `e988a64c`, no code change)

| Check | Known steps dropped | If lifted, steps with a gene: known / others (others backed) |
|---|---|---|
| The search loop's KEGG map listing shows 20 reactions, in R number order (`agent_tools.py:182`) | 45 | 46 / 1295 (207) |
| Pick-up needs compounds on both sides (`agent_pick.py:52`) | 19 | 12 / 605 (116) |
| Frame map cap (`kegg.py:223`) | 11 | none |
| Connect: the main pair is not ours | 8 | 10 / 838 (382) |
| Connect: no gene | 4 | none |
| Module between check | 3 | 2 / 24 (3) |
| Already joined | 1 | not measured |

- These are upper bounds: every step let through counts as solid. No check can simply be removed.
- The map listing differs from the rest: it does not add steps, it hides them from the model, which then picks. All 45 were cut before the model saw them.
- A better listing (reactions with a gene and a shared compound first) is part 2 of job 128. A safety filter stopped that job, so it stays parked until the
  product owner decides. It was not tried again under another name.

## What dashing paper-only steps costs (the seven audited Sonnet runs, `SONNET_AUDIT.md`)

The rules of jobs 126 and 129 were run on the 107 marked solid steps, 90 right and 17 wrong (code `e988a64c`, no missed lookup).

| | Solid | Right | Wrong |
|---|---|---|---|
| Before | 107 | 90 (84%) | 17 |
| Job 126 alone | 82 | 75 (91%) | 7 |
| With job 129 | 84 | 77 (92%) | 7 |

- Job 126 dashes 10 of the 17 wrong steps and 15 right ones. Job 129 brings back 2 of the 15 (dev24/124 r7 and r11) and none of the wrong ones.
- 13 right steps stay dashed: 6 transports, which job 129 cannot confirm because it reads KEGG reactions, and 7 reactions.
- This applies two rules to finished files. A new run could differ. On our own 103 rows job 129 kept 24 steps, 23 right and 1 wrong.

## Job 141: one more turn after the first "done", tried live and dropped

The model is told once which compounds are loose, and asked to search or to say done again. Paired test: the saved replies up to "done", then live requests.
The two rows were chosen by a rule set before looking at their missing steps (a known list, many calls left, most loose ends).

| Row | Loose ends | Calls left | Live requests | New searches | Backed | Covered |
|---|---|---|---|---|---|---|
| pb36/17 | 40 | 35 | 1 | 0 | 63/64, no change | 24/29, no change |
| dev24/122 | 27 | 37 | 1 | 0 | 20/22, no change | 7/26, no change |

Both times the model said done again at once. Cost $0.005. It is two replies, so it shows that this wording did not help here, not that the loop cannot do more.
Not tried, for a later round: a turn that must make a search, or code that searches for the loose ends itself. dev24/122 still misses 19 of 26 known steps.

## Job 146: the search loop's gene check reads EC numbers only, measured and not built

103 open rows (`r3`), 289 search loop steps held by the check.

| Rule | Steps let in | Right | Wrong | Unclear | Known steps gained |
|---|---|---|---|---|---|
| (a) KEGG's KO link gives a gene of the organism | 12 | 7 | 4 | 1 | 5 by the scorer, 3 of them on right steps |
| (b) KEGG calls the reaction spontaneous | 5, all in one row | 3 | 1 | 1 | 0 |

(a) lets in more than one wrong step for every two right ones, and (b) finds no known step. 45 held steps with a Rhea id could not be judged by either rule.

## Round 4: job 139, `39387032`

A step runs the way KEGG draws it when only its side molecules can tell, "[name]" is "name", and a summary step gives way only to a chain that uses all of it.

| Set | Backed before (`r3`) | Backed after (`j139b`) | Covered before | Covered after |
|---|---|---|---|---|
| set32 | 315/357 | 315/357 (88%) | 198/280 | 198/280 (71%) |
| fresh24 | 134/181 | 134/181 (74%) | 90/277 | 91/277 (33%) |
| dev24 | 252/292 | 252/292 (86%) | 122/300 | 122/300 (41%) |
| pb36 | 605/678 | 603/677 (89%) | 393/593 | 390/593 (66%) |
| **Open sets** | **1306/1508 (87%)** | **1304/1507 (87%)** | **803/1450 (55%)** | **801/1450 (55%)** |
| hold, totals only | 80/95 | 80/95 (84%) | 47/135 | 47/135 (35%) |

- 5 steps written backwards now run the right way, 4 copies are gone, and 3 right reactions that were hidden or lost show in the SBML and the drawing.
- Covered falls by 3 in pb36 because the known list has those three steps backwards, or matched them on thioredoxin only. The review checked each against
  KEGG's arrows and UniProt (P23921, P31350). They are not lost steps.
- Price: pb36/3 r15 loses a right place (ERRORS A139).
- 113 rows, no crash. pathway.json, SBML and drawing agree in all 103 open rows.

## Job 144: a module shortcut counts only when its product comes from that input, `5ced4ae5`

A step with two main inputs was read as a short form of a KEGG module although its product comes from the other input. KEGG's own pair data now decides.

- Audited run dev24/113: the four wrong steps are gone and no right step was lost (9 of 11 solid before, 5 of 6 after).
- Our 113 saved rows: no step and no score changes, hold included. So the scores under round 4 still stand.
- The review scanned 1,040 possible shortcuts in saved KEGG records: 81 are refused, nearly all rightly. It also found two small faults, fixed in `54ef7ab7`.
  The full replay was run before those two fixes; after them, only dev24/113 and the unit tests.
- Still open: a shortcut with one main input is not checked. KEGG's pair data leaves out some real sources, so a refusal is strong evidence and not proof.

## Job 143: Reactome steps, `b11da089`

Black box events and steps with a set of small molecules are no longer dropped in silence. A Reactome step that names an enzyme is solid only when that enzyme has a gene of the organism. A black box step that names none is dashed.

- Known steps +1 (R-HSA-2408544). Wrong solid steps -2 (R-HSA-2408530, R-HSA-2408548). Wrong added 0.
- One right step went from solid to dashed: R-HSA-2408536, because Reactome names only a placeholder enzyme. About 7% of human metabolic records that name an enzyme are like this.
- One dashed step the audit calls right is gone, KEGG R09365: a new step closes the chain it joined.
- Of the 10 new solid steps, 1 is a new known step, 6 are real but written as classes of molecules, and 3 repeat steps already in the file. So most of the rise in backed is not progress.
- The first version asked UniProt for a reviewed entry. It dashed 31 of 35 plant steps that name a gene in maize, tomato, soybean and rice. The review caught it; our rows hold only Arabidopsis and could not.
- Open: ERRORS A140, three rice steps with an unknown enzyme stay solid.

## Job 145: a cofactor that is the pathway's own subject, `7c257031`

In a pathway named for a cofactor, a step made of cofactors alone can now pass the search loop's id check. The step and the cited equation must hold the same compounds, water and protons aside.

- Audited run dev24/124: NAD kinase and NADH kinase go from dashed to solid (19 to 21), both right (RHEA:18629, RHEA:12260). Nothing else changes.
- Our 113 saved rows: no step changes, as saved searches are replayed as they were. The effect on a live run is not tested.
- Open: a step written backwards, or with a compound on the wrong side, still passes. None of 958 such proposals in the saved logs does this.

## Final scores of the six jobs, `7c257031` (label `fin2`)

| Set | Backed before (`j139b`) | Backed now | Covered before | Covered now |
|---|---|---|---|---|
| set32 | 315/357 | 317/359 (88%) | 198/280 | 198/280 (71%) |
| fresh24 | 134/181 | 134/181 (74%) | 91/277 | 91/277 (33%) |
| dev24 | 252/292 | 250/290 (86%) | 122/300 | 123/300 (41%) |
| pb36 | 603/677 | 610/684 (89%) | 390/593 | 390/593 (66%) |
| **Open sets** | **1304/1507 (87%)** | **1311/1514 (87%)** | **801/1450 (55%)** | **802/1450 (55%)** |
| hold, totals only | 80/95 | 80/95 (84%) | 47/135 | 47/135 (35%) |

113 rows, no crash, no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows. 601 unit tests pass.

## Job 147: the search loop ends early, measured on 100 scored rows (648 known steps missed)

Each loose end of the file at the loop's end is searched in KEGG by code. 1,209 loose ends, median 10 a row.

| Who adds | Known steps | Others |
|---|---|---|
| Code, reactions on the pathway's own map or module | 4 | 18 |
| Code, both sides loose | 12 | 308 |
| Code, joins two steps that belong | 23 | 271 |
| The model picks from the first 8 hits a compound: most it could find | 69 | 1358 |
| The same, at the rate it picked from its own past searches | about 34 | about 212 |

So code does not add steps by itself. Job 152 builds the last form and tests it live. The rate is a guess until then.

## Job 149: the rest of the Reactome import, measured and dropped

8 loop steps rest on Reactome alone and all name an enzyme gene. No saved row changes. The three rice steps of ERRORS A140 are right chemistry, so dashing them only loses right steps.

## Jobs 150 and 151: the KEGG map listing, not merged

Job 150 (only reactions that share a compound with the file) offers fewer known steps than today, 48 against 80 on 48 rows, and its join rule loses a right step.
Job 151 (every reaction with a gene) was stopped by a safety filter before any edit. It is not tried again.

## Job 152: code searches, the model picks. Not built

A safety filter stopped the coder while it was reading saved runs, before any edit. It is not known what it objected to. Not tried again, so the idea of job 147 is still untested.
One thing it settled: the six loops that end by a failed model call do so only in the replay, where no reply was saved. No real run logs a failed call, so there is no retry fault. One of the six (fresh24/208) really ended at the 600 s time limit.

## Job 148: connected steps of neighbouring maps, `3b8e7248`

Product owner, 2026-12-24: a neighbouring pathway's step is fine when it is connected and correct. A dashed step of another KEGG map is now solid when the organism has a gene for it and it makes or uses a main compound of a step that belongs. One step out, no chain. Not when it runs against KEGG's arrow, when no arrow can be read, or when it copies a solid step.

| Set | Backed before (`fin2`) | Backed now (`j148b`) | Covered before | Covered now |
|---|---|---|---|---|
| set32 | 317/359 | 333/375 (89%) | 198/280 | 202/280 (72%) |
| fresh24 | 134/181 | 145/195 (74%) | 91/277 | 108/277 (39%) |
| dev24 | 250/290 | 250/290 (86%) | 123/300 | 123/300 (41%) |
| pb36 | 610/684 | 623/697 (89%) | 390/593 | 394/593 (66%) |
| **Open sets** | **1311/1514 (87%)** | **1351/1557 (87%)** | **802/1450 (55%)** | **827/1450 (57%)** |
| hold, totals only | 80/95 | 81/96 (84%) | 47/135 | 47/135 (35%) |

- 43 steps raised, 0 lost. Coder: 34 right, 3 wrong, 6 unclear. Reviewer, before seeing that: 36 right (3 of them copies), 4 wrong, 3 unclear.
- The bar set before the build was 85% right. 84% misses it by one step. Taken in all the same: known steps rise, no right step is lost, and 9% wrong is below the file's 13%.
- It fires in 7 of 103 open rows. 17 of the 25 known steps come from one combined KEGG map. Without that map, 8 known steps and 79% right.
- The scorer is unchanged. Steps that fail only for their pathway but are connected: 29, counted apart. With them backed would read 1380/1557.
- Of 24 older steps called wrong only for their pathway, the ruling clears 3.
- Open: a step KEGG draws both ways can be raised in the wrong direction (set32_s_cysteine r20). 9 raised steps still join no older step in the SBML.
- 113 rows, no crash. pathway.json, SBML and drawing agree in all 103 open rows. 604 unit tests pass. No live run.

## Round of 2026-12-24, second part (code `3b8e7248`)

| Job | Question | Result |
|---|---|---|
| Plant rerun | does job 148 help on 100 names we never tuned on? | solid 640 to 674, thin rows 38 to 38, rows with no solid step 18 to 19, 3 rows failed with no paper. 35 steps went solid through job 148 in 9 rows. Independent review: 31 right, 2 wrong, 2 unclear; 27 (77%) right and connected; 6 random, all in 2 rows. Kept. A limit on very common joining compounds would drop 4 random and 2 good steps in one row: not added |
| 155 | records the loop cites that no search returned | 410 steps, 0 of 90 KEGG and Rhea ids fit: made up. Not built (A148) |
| 156 | solid loop steps resting on another reaction's record | 459 steps, 432 hold every main compound, 2 are solid only because of a wrong record. Not built (A149) |
| 153 | repeated ketone step; OXCT1 drawn as a molecule | merged `21b3202c`, 608 unit tests. Scores unchanged, no step added, removed or restatused. Review found a crash of the SBML writer when such a protein sits in a solid step; fixed and proved on the saved run. BHB, BH4 and D-glucose repeats left: joining could merge two molecules (A145, A146) |
| 158 | look up dashed steps by their molecules, whatever id the model cited | 1,084 dashed steps with no record in 203 rows. 64 match a KEGG reaction with a gene, 45 of them copies; 1 known step, 10 right new steps of 19. Judged right 37 of 45 (coder, from the KEGG record). Not built. 636 steps cannot be looked up: a molecule has no KEGG id (A152), so job 160 |
| 154 | steps dashed for no gene: real gap or our lookup? | stopped by a safety filter, not retried. Unchecked first sort of the 59 known steps: 21 real gaps, 17 lookup misses, 14 no EC, 4 no enzyme, 3 other organism. No fix measured, nothing built (A147) |
| 160 | molecules that get no id because the name is short | 611 names: 121 abbreviations, 43 spellings, 151 classes, 60 proteins or carriers, 205 full names, 31 not molecules. Best rule (exact KEGG name for the written-out form): 112 ids, 38 of 40 right. With job 158 at most 15 right others, 0 known steps, 16 repeats removed. Gate not passed, not built (A153). Side fault: abbrev.pairs glues a heading onto a long form |
| 161 | are the never extracted known steps stated in papers we hold? | 338 steps, 199 papers: 33 have both sides in one sentence, 10 are really stated (6 never given to extraction, 2 missed by the model, 1 wrong shape, 1 dropped). 146 steps sit in 33 rows with no paper for extraction. No extraction change worth building (A154). Side fault: full text drops the abstract in 87 of 88 XML papers |
| 163 | does a paper push out steps found without one? | 12 known rows run as if they had no paper: known solid 127 now, 125 without, 127 together, 7 other new steps. Gate failed, rest not run. Two normal runs of 6 rows differ by 3 known and 13 other steps: that is the size of chance (A156) |
| 162 | loosen the search when the whole pathway name finds nothing | 10 of 114 no-paper rows are lost to the exact phrase, 33 find nothing either way. 27 rows live, one run a side: with a paper 1 to 10; 12 open rows known solid 32 to 31, backed 37/43 to 34/48; 9 of 24 kept papers on the pathway. Dropped, not merged, new steps not judged (`slim/fetch-j162`, A155) |
