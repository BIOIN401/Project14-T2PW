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

## 2. Rounds
| Round | Tried | Before | After | Kept | Lines | Usage |
|---|---|---|---|---|---|---|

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
