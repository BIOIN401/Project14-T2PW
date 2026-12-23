# Overnight work and tests, 2026-12-23

Base commit `6a05e6de` (slim/loop). No OpenRouter call. Times are local. This file is filled in as sections finish.

## 1. Jobs
| Job | What | State | Measured effect | Lines t2pw_slim / tests |
|---|---|---|---|---|
| 99 | KEGG module title in the name; tRNA step | left out | unused names X: 3 listed found, 33 unlisted; 0 and 5 | 0 / 0 |
| 101 | MetaCyc membership as a scope reason | left out | 1 of 2000 solid steps back | 0 / 0 |
| 102 | D- or L- name takes the other isomer's KEGG module | merged `6a05e6de` | 8 wrong solid steps gone, 5 right ones dashed; 14 rows 0 lost, 0 gained | +46 -6 / +28 |
| 104 | UniProt family species check (job 89) | left out | 103 runs: 99 steps held back, route asked on 0, raised 0 | 0 / 0 |
| 105 | An id of the other D or L form does not ground a step | merged `68e70390` | insurance: 0 cases in 103 saved runs, 0 solid steps lost or gained on 16 rows | +8 / +23 -1 |
| 106 | Total time limit per request, failed model tries in the cost record, empty drawing says so | merged `4dd1c941` | run safety, no step changes | +55 -18 / +89 |
| 108 | A bare "Membrane" or "Microsome" no longer blocks a place | merged `27b38b40` | solid steps with no place 826 to 818 of 1855 | +5 -2 / +3 |
| 98 | UniProt pathway lines give steps for a named pathway | merged `bda899c6` | 103 unused names: 18 listed steps found, 0 lost, 14 unlisted added; of the 15 first added, 1 wrong and 3 other route by the review | +187 -12 / +64 |
| 107 | Wrong or doubled solid steps | left out | counts only (A89): no rule removed more wrong than right | 0 / 0 |
| 114 | A compound on both sides of a step stopped the whole Rhea stage | merged `79f0de6e` | crash gone (1 of 103 runs); no solid step changed | +6 -6 / +17 -1 |
| 103 | Two spellings or charge forms of one side molecule | merged `0b76e299` | 5 doubled solid steps gone, 0 right lost on 42 rows; covered unchanged | +4 -5 / +16 |
| 117 | Species KEGG does not list (found by a break test) | merged `a2240fe7` | wrong solid steps 9 to 0 and 5 to 0; known species unchanged | +37 -8 / +12 |
| 100 | Native tool calls | on its branch `slim/fetch-j100` | every recorded reply read (530 replies, 2174 steps, 0 refused); waits for one live turn | +187 -55 / +188 |

## 2. Rounds
| Round | Tried | Before | After | Kept | Lines | Usage |
|---|---|---|---|---|---|---|
| 1 | 109: species test by Rhea reaction | 22 more steps solid | 12 right, 7 not of the pathway | reverted (A92) | 0 | 46% |
| 1 | 110: place from GO terms when UniProt states none | 818 of 1855 solid steps with no place | 697; 0 steps lost | kept `c2f3f3b6` | +52 -7 / +11 | 45% |
| 1 | 111: a paper about another species, judged whole | 21 wrong steps in one run | helps that run only | not built (A89) | 0 | 43% |
| 2 | 112: KEGG's modules settle a hydrolysis with one product | 2 solid steps backwards | 0 backwards; covered 59 to 58 of 65 on pb36/5, where PathBank writes the step backwards | kept `acc1ede7` | +7 -1 / +14 | 45% |
| 2 | 113: two oxidation states are not one compound with a typo | 12 wrong joins in saved runs | 1 | kept `fc9a3450` (A95) | +7 -5 / +11 | 46% |
| 3 | 116: a step the model marked as another pathway's | backed 90/159 on the 8 rows it changes | 90/147: 10 wrong and 1 unclear step dashed, 0 right lost; covered unchanged | kept `8dcd6afe` | +15 -1 / +17 | 46% |
| 3 | 115: one compound under two names | 14 rows: backed 205/331, covered 104/188 | 206/332, 105/188; 3 doubled solid steps gone, 0 right lost; one step now split right into its NAD and NADP forms | kept `77509247` (A97) | +56 -4 / +76 | 48% |
| 4 | 119: a step held backwards against KEGG's arrow (test plan) | 4 solid steps backwards | 0; 0 right lost on 20 rows. Limit: a reaction that runs both ways can be turned wrong on its own map, seen only in built cases | kept `2bb1ce55` (A101) | +4 -4 / +4 -2 | 49% |
| 4 | 118: the organism a person typed is read through NCBI (break test) | "human", "E. coli", "baker's yeast": 0 solid; "onion" ran on a bacterium's genes | same as the full names (8, 9, 9); onion 0; a genus or a kingdom is refused with a note; 130 names, no wrong organism | kept `352fd16e` (A100) | +112 -54 / +32 | 50% |
| 5 | 120: the parts of another pathway's step (hand check) | 5 wrong solid steps | 0; 0 right lost on 103 rows | kept `eddec2dd` (A102) | +12 -4 / +33 | 50% |
| 5 | 122: a short symbol took a stranger's id (hand check) | 8 wrong ids | 0; 0 right ids lost, no step changed | kept `951f9a34` (A104) | +32 -12 / +15 | 50% |
| 5 | 121: the same compounds in and out (hand check) | 5 empty solid steps | 0; no other status changed on 103 rows | kept `90a25ef9` (A103) | +6 -0 / +17 | 51% |
| 6 | 123: a generic Reactome compound became a specific one (hand check) | pb36/17 85 solid, ceramide steps doubled; human heme: 2 wrong steps | pb36/17 79 solid, the ceramide steps joined; both heme steps right; 0 right lost on 19 rows | kept `395ccada` (A105). A smaller version left the 2 heme steps wrong | +20 -0 / +40 | 51% |
| 7 | 124: a step drawn twice, because the last join ran before the places and Rhea ids were known | 12 rows: 251 solid, backed 179, covered 87/147 | 243 solid, backed 172, covered 87/147; 9 second copies joined, all 9 right, 0 steps lost | kept `b7807a08` (A106) | +28 -8 / +18 | 51% |
| 8 | A paper step linked to nothing passes no link on (xylitol row) | 103 rows, scratch only | 3 wrong steps dashed, but 7 right ones too | dropped (A107) | 0 | 51% |
| 9 | 125: the cofactors of two database records added into one step (second hand check) | 11 solid steps list both ATP and GTP, or NAD and NADP, or the like; 23 rows backed 544/657 | each is one whole reaction; backed 549/657, covered 387/501 both, 0 solid steps lost | kept `e093d124` (A108). The coder's first version left 4 steps on the wrong record, caught in review | +26 -7 / +53 | 53% |

## 3. Baseline: every saved run replayed on `6a05e6de`
113 rows (103 open, 10 hold), 0 crashes. Not replayable, no cached replies: set32 s_urea, pb36 11 and 16.
Rows with no recorded search reply, so thinner than the real run: dev24 107 and 124, fresh24 203 and 224.

| Set | Job 91 backed | Now backed | Job 91 covered | Now covered |
|---|---|---|---|---|
| set32 | 362/506 (72%), 32 rows | 332/468 (71%), 31 rows | 215/289 (74%) | 207/280 (74%) |
| fresh24 | 159/314 (51%) | 143/277 (52%) | 96/277 (35%) | 97/277 (35%) |
| dev24 | 260/369 (70%) | 259/365 (71%) | 110/300 (37%) | 118/300 (39%) |
| pb36 open | 666/826 (81%), 26 rows | 598/733 (82%), 23 rows | 448/672 (67%) | 394/575 (69%) |
| hold, totals only | 85/126 (67%) | 84/117 (72%) | 50/135 (37%) | 49/135 (36%) |

Rows differ between the two columns for set32 and pb36, so compare the shares there, not the counts.
Backed steps lost and gained: fresh24 18 and 6 (10 of the 18 in row 224, which has no recorded replies), set32 11 and 2,
dev24 11 and 10, pb36 2 and 2. Several "lost" ones are the same reaction written with another coefficient.
Output check on the 103 open rows: pathway.json, SBML and drawing hold the same steps on all 103, and no step lacks its why.
This is the baseline that the frozen commit is compared with. The full test plan on the frozen commit follows below.

## 4. Break tests (commit `c2f3f3b6`, no model key, real databases, real failures)
| Test | Result |
|---|---|
| Misspelled "Glycolisis", nonsense name, "///" | ends "failed", no step, no crash, says why |
| "β-Alanine Metabolism", human | 38 steps, 22 solid |
| "Urea Cycle" for "Homo sapins" (no such organism) | FAULT: 5 solid steps with no species check. Fixed by job 117, rerun on `a2240fe7`: 0 solid |
| "Thiamine Biosynthesis" for a tardigrade (not in KEGG) | FAULT: 9 solid steps of a module KEGG titles "prokaryotes". Fixed by job 117, rerun on `a2240fe7`: 0 solid |
| Every host unreachable, empty cache | ends "failed" after 106 s, names the hosts it could not reach |
| Killed after 12 s, then run again | 0 processes left, the second run starts clean |
| Model reply cut in the middle (local socket) | caught as a failed call, no crash (`a2240fe7`) |
| GO requests refused (job 110) | 0 of 522 stated places lost, a note on each step |

Rhea answered in 39 s per request tonight. A run waits for it at most 15 minutes in all, then goes on without it.
Not tested: how the model handles a misspelled name (no live calls).

## 5. Frozen commit `a2240fe7`: every saved run replayed
113 rows (103 open, 10 hold), 0 crashes, 0 processes left. Scores against the baseline of section 3, on the same rows:

| Set | Backed before | Backed now | Covered before | Covered now |
|---|---|---|---|---|
| set32 (31) | 332/468 (71%) | 334/466 (72%) | 207/280 | 207/280 (74%) |
| fresh24 (24) | 143/277 (52%) | 147/276 (53%) | 97/277 | 103/277 (37%) |
| dev24 (24) | 259/365 (71%) | 265/370 (72%) | 118/300 | 121/300 (40%) |
| pb36 open (23) | 598/733 (82%) | 602/742 (81%) | 394/575 | 392/575 (68%) |
| hold, totals only (10) | 84/117 (72%) | 85/118 (72%) | 49/135 | 49/135 (36%) |

pb36/32 has a finished run again (job 114): backed 8/14, covered 4/18, not in the table.
The two covered steps lost on pb36: one where PathBank is backwards (job 112), and pb36/9 r10, a fault, see below.
Solid steps on the open rows: 1984 to 1996.

FAULT found by comparing directions: four solid steps ran backwards against KEGG's own arrow, two of them since job 98
(dev24/107 r33, pb36/9 r10), two older (dev24/111 r25, pb36/23 r9). One cause. Fixed by job 119, which also turns a fifth, dashed one (pb36/3 r24).

## 6. Frozen commit: output checks on the 103 open rows
| Check | Result |
|---|---|
| SBML loads in libsbml with no error | 103 of 103 |
| Solid steps the same in pathway.json, SBML and drawing; dashed ones not in the SBML | 103 of 103 |
| Every step has its why | 3835 of 3835 |
| Species check of the paper's quotes ran | 103 of 103; 48 quotes about another species, 99 steps made dashed |
| Dashed steps whose record names the species or a missing gene | 453, on 74 rows |
| Scope check dashed a step | 24 steps on 12 rows |

Drawings opened as pictures: 12 rows, 5 from the baseline (dev24/101, fresh24/203 and 221, pb36/5 and 23) and 7 from the frozen
commit (set32 choline and Kdo, fresh24/218, dev24/118, pb36/9, 30 and 34). No broken arrow, no cut name.
| Seen | Where |
|---|---|
| One reaction drawn up to three times, its compound under two names | set32 Kdo (R1, R7, R10); job 115 |
| A solid step drawn backwards | pb36/9 R10; job 119 |
| A place "Cells" drawn inside the cytosol, as the target of an export | pb36/30 T4, open |
| About 100 steps, readable only zoomed in | pb36/5 |
| A wide oval or enzyme box covers a side molecule or an arrow tip | pb36/34 R6, R8, open |
| Number and place badges overlap | several, small |

The same compound is drawn once per place, so one pathway can show it twice.

## 7. Hand check of solid steps (frozen commit)
60 random solid steps, 30 of them from the open pb36 rows 21 to 35 that were never hand checked, read against KEGG, Rhea, UniProt and
Reactome records by an agent that wrote none of the code. One row per step: `HAND_CHECK.md`.

| Set | Right | Wrong | Unclear |
|---|---|---|---|
| pb36 rows 21 to 35 | 18 | 11 | 1 |
| All other open rows | 22 | 7 | 1 |
| All 60 | 40 (67%, range about 54 to 77%) | 18 | 2 |

By source: database only 34 of 41 right, paper and database 3 of 4, **paper only 3 of 15**. Paper-only steps are 386 of the 1893 solid ones.
All 68 changed lines since the baseline: 21 only changed a name or charge form; 30 new steps, 25 right, 4 wrong, 1 unclear (none of the
4 from the new UniProt pathway lines); 17 gone, 15 of them wrong or doubled, 1 right (pb36/9 r10, job 119), 1 for Angad to judge.

| Cause of the wrong steps | Steps | What now |
|---|---|---|
| The parts of another pathway's step come in as this pathway's | 3 | fixed, job 120 |
| The organism has a gene for the EC number, but it does something close and different | 2, and 2 new ones | open: KEGG's own gene link has the same gap |
| An inner stage of one enzyme kept as a step | 2 | open |
| Products of an engineered yeast given to yeast | 2 | open |
| A passage about bacteria given to human, no Latin name in it | 2 | open |
| A generic Reactome compound became a specific one | 2 | fixed, job 123 |
| Many steps drawn as one, with an enzyme that does one part | 2 | Angad's call |
| Same compound on both sides | 1, and 4 more rows | fixed, job 121 |
| "Pi" read as phenyl isocyanate | 1 | fixed, job 122 |
| Sharing glycine was enough to belong (tRNA charging) | 1 | Angad's call |

BACKED says 53 to 81% on the same rows, so it is not far off; the hand check is stricter on what belongs.

## 8. Job 100, native tool calls
All 530 recorded replies were read through the new code: 2174 steps, 0 refused. **Live check, Dec 23: not passed, branch left unmerged.** One request, $0.00098, never repeated (the script was capped at one HTTP request first, because the client retries by itself).

| Point | Live reply |
|---|---|
| The provider takes the tools | yes: HTTP 200 from Inworld, model gemma-4-31b-it, 8855 tokens in, 24 out |
| It comes as a tool call | yes: one call, no text beside it, finish reason `tool_calls` |
| `steps` is a list | yes, but empty |
| Steps as full as before | **no**: 0 steps. The recorded reply at the same turn had 1 |
| The search is about the pathway | **no**: `go` with GO:0006914, which QuickGO names autophagy. The pathway is carotenoid biosynthesis. The recorded reply looked up KEGG R06948, a step of the route |
| `done` too early, or the text "null" | no |

So the format works and the content of this reply was worse. It is one reply, so it does not prove that tool calls make the model worse. The body is in `C:/t/slimfetch/j100/live_response_1.json`.
To settle it: the same recorded turns asked in both forms, about 10 turns each, about $0.02. That is a paid run, so it waits.

## 9. Not tested
- Any live model call. How the model reads a misspelled name, and native tools live.
- set32 s_urea, pb36 11 and 16: no recorded replies. dev24 107 and 124, fresh24 203 and 224 have no recorded search replies.
- The ten hold rows by hand: totals only, by rule.
- A database that is down for part of a run was tested for GO, Rhea and NCBI, not for each of the others.

## 10. First paid run
Two pathways, after the live turn of job 100: Pterine Biosynthesis, human (fresh24/204) and Lipopolysaccharide Biosynthesis III, E. coli
(dev24/120). Command: `bash C:/t/fast/par2.sh C:/t/slimfetch/j92/live.txt C:/t/fast/<out> <frozen tree> 2`.

## 11. Last good commit `b7807a08`: replay and unused names

All 113 saved runs again: 0 crashes, 0 processes left. In all 103 open rows pathway.json, SBML and drawing hold the same solid steps. No model call.

| Set (rows) | Backed `a2240fe7` | Backed `b7807a08` | Covered before | Covered now |
|---|---|---|---|---|
| set32 (31) | 334/466 (72%) | 328/455 (72%) | 207/280 | 207/280 (74%) |
| fresh24 (24) | 147/276 (53%) | 148/276 (54%) | 103/277 | 103/277 (37%) |
| dev24 (24) | 265/370 (72%) | 264/369 (72%) | 121/300 | 123/300 (41%) |
| pb36 (24) | 610/756 (81%) | 611/746 (82%) | 396/593 | 396/593 (67%) |
| hold (10, totals only) | 85/118 (72%) | 85/116 (73%) | 49/135 | 49/135 (36%) |

- Backed counts fall in set32 because second copies of a step no longer count twice.
- pb36/4 covered 17/18 to 16/18: the ribulose/xylulose 5-phosphate epimerase now stands in the paper's direction (job 115). KEGG writes it both ways, so it is not a wrong step. pb36/9 gains one.
- fresh24/221 (xylitol) goes from 12 to 15 scored solid steps, and the 3 extra ones do not hold up. Two are database steps tied to a paper step that is itself linked to nothing (A107); the third came with them when glucose 6-phosphate became one compound.

**Unused names.** 48 names never used before, databases only, run once, `6a05e6de` against `b7807a08`. Listed steps found solid: 16 to 22 of 338 (11 gained, 5 lost). Unlisted solid steps: 5 added, 7 gone. 9 of the 48 names changed.
The 5 lost steps are still in the output, but dashed. Their three organisms have no KEGG genome, so nothing backs the steps for that species. Open: "Prevotella copri" gets no NCBI match, although another renamed species does.

**Second hand check.** 50 new random solid steps of `b7807a08`, records read one by one: 36 right (72%), 12 wrong, 2 unclear. The first check had 40 of 60 (67%), so this is not proof of a gain.

| Steps resting on | Right | Wrong | Unclear |
|---|---|---|---|
| A database | 31 of 40 | 8 | 1 |
| Papers alone | 5 of 10 | 4 | 1 |

| Cause | Open rows | State |
|---|---|---|
| The cofactors of two database records added into one step (ATP and GTP, NAD and NADP) | 13 steps in 11 rows | 11 solid steps fixed, job 125 |
| A gene for the EC number taken as proof of the exact reaction | at most 39 steps in 23 rows, many of them right | needs the live model |
| Another pathway's step stays | not countable by a scan | needs the live model |
| Several reactions drawn as one paper step | 13 steps in 12 rows name no enzyme | a trial lost 4 to 5 right steps; decision 1 below |
| The organism is given in ordinary words | not countable by a scan | needs the live model |
| One compound under two names inside a step | 3 steps in 2 rows | open, small |

Every step: `HAND_CHECK_2.md`.

**Last commit `e093d124`.** All 113 rows replayed once more: 0 crashes, outputs agree in all 103 open rows, and the only solid steps that changed are the 11 of job 125.

| Set | Backed | Covered |
|---|---|---|
| set32 | 329/455 (72%) | 207/280 (74%) |
| fresh24 | 149/276 (54%) | 103/277 (37%) |
| dev24 | 264/369 (72%) | 123/300 (41%) |
| pb36 | 614/746 (82%) | 396/593 (67%) |
| hold, totals only | 85/116 (73%) | 49/135 (36%) |

**Why the loop stopped.** Not usage (53% of the 80% limit). Round 8 brought nothing and round 9 corrected 0.6% of the solid steps. The second hand check found nothing else that is cheap: what is left needs the live model or one of the decisions below. That is one round with no gain and one small one, not strictly two with none.

## 12. For Angad to decide

1. Does a step count as right when its enzyme does only one part of it? The hand check goes from 40 to 42 of 60 if yes.
2. Paper-only solid steps: 3 of 15 were right in the hand check. Keep them solid, or dash those no database confirms?
3. Does a step belong when it supplies or uses the pathway's compound but sits on another KEGG map (tRNA charging; glutathione r16 and r17)?
4. Does a real reaction by a side enzyme count as a step of the named pathway (job 109)?
5. May the ten hold rows be opened for a hand check?
6. Should a run end as "incomplete" when no model call answered but KEGG gave solid steps (A32)?
7. May a file made only of UniProt lines stay solid when nothing was judged?
8. Job 100: is an 80% bigger request fine for at most 6 of 1021 turns?
9. PathBank as proof in backed; and pb36/5, where PathBank itself is backwards.
10. A class name with more than 8 ChEBI matches gets no id: keep? And may "Pi" be read as phosphate?
11. Delete the `SLIM_EXTEND` and `SLIM_VERIFY` settings?
12. Housekeeping: a credit limit on the key, `UNPAYWALL_EMAIL`, where the 14 hand-played runs are, and clearing old worktrees (`C:/t/frz-*`, `C:/t/slimfetch/wt*` except wt82, wt83 and wt84).
