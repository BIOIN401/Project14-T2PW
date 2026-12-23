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
| 100 | Native tool calls | on its branch `slim/fetch-j100` | every recorded reply read (530 replies, 2174 steps, 0 refused); waits for one live turn | +187 -55 / +188 |

## 2. Rounds
| Round | Tried | Before | After | Kept | Lines | Usage |
|---|---|---|---|---|---|---|
| 1 | 109: species test by Rhea reaction | 22 more steps solid | 12 right, 7 not of the pathway | reverted (A92) | 0 | 46% |
| 1 | 110: place from GO terms when UniProt states none | 818 of 1855 solid steps with no place | 697; 0 steps lost | kept `c2f3f3b6` | +52 -7 / +11 | 45% |
| 1 | 111: a paper about another species, judged whole | 21 wrong steps in one run | helps that run only | not built (A89) | 0 | 43% |
| 2 | 112: KEGG's modules settle a hydrolysis with one product | 2 solid steps backwards | 0 backwards; covered 59 to 58 of 65 on pb36/5, where PathBank writes the step backwards | kept `acc1ede7` | +7 -1 / +14 | 45% |
| 3 | 116: a step the model marked as another pathway's | backed 90/159 on the 8 rows it changes | 90/147: 10 wrong and 1 unclear step dashed, 0 right lost; covered unchanged | kept `8dcd6afe` | +15 -1 / +17 | 46% |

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
| "Urea Cycle" for "Homo sapins" (no such organism) | FAULT: 5 solid steps with no species check. Job 117 |
| "Thiamine Biosynthesis" for a tardigrade (not in KEGG) | FAULT: 9 solid steps of a module KEGG titles "prokaryotes". Job 117 |
| Every host unreachable, empty cache | ends "failed" after 106 s, names the hosts it could not reach |
| Killed after 12 s, then run again | 0 processes left, the second run starts clean |
| GO requests refused (job 110) | 0 of 522 stated places lost, a note on each step |

Rhea answered in 39 s per request tonight. A run waits for it at most 15 minutes in all, then goes on without it.
Not tested: how the model handles a misspelled name (no live calls).
