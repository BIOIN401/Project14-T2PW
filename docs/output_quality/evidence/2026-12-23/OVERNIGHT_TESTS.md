# Overnight work and tests, 2026-12-23

Base commit `6a05e6de` (slim/loop). No OpenRouter call. Times are local. This file is filled in as sections finish.

## 1. Jobs
| Job | What | State | Measured effect | Lines t2pw_slim / tests |
|---|---|---|---|---|
| 99 | KEGG module title in the name; tRNA step | left out | unused names X: 3 listed found, 33 unlisted; 0 and 5 | 0 / 0 |
| 101 | MetaCyc membership as a scope reason | left out | 1 of 2000 solid steps back | 0 / 0 |
| 102 | D- or L- name takes the other isomer's KEGG module | merged `6a05e6de` | 8 wrong solid steps gone, 5 right ones dashed; 14 rows 0 lost, 0 gained | +46 -6 / +28 |
| 104 | UniProt family species check (job 89) | left out | 103 runs: 99 steps held back, route asked on 0, raised 0 | 0 / 0 |

## 2. Rounds
| Round | Tried | Before | After | Kept | Lines | Usage |
|---|---|---|---|---|---|---|
