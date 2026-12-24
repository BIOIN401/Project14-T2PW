# Handoff, 2026-12-23

Read `NOW.md` first (the goal, the count, the next job), then this, then `ROUNDS.md` (newest scores and jobs), then `OVERNIGHT_TESTS.md` (every job, round and test) and `HAND_CHECK_3.md`.

## State

- `slim/loop` is pushed after every merge: pull it to be current. Last code commit: `3b8e7248` (job 148). 604 unit tests pass. No code job is open.
- Newest replay label: `j148b`, made on exactly this code: all 113 saved runs, 0 crashes, no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows.
- KEGG refusals have stopped for code from `e988a64c` on. Older trees are outside the machine's limit (`ROUNDS.md`, KEGG).
- OpenRouter credit was topped up on 2026-12-23 ($49.79 before the model comparison, as reported by that session). Paid runs: one or two pathways at a time, gemma-4-31b-it.
- Weekly usage 82% early on Dec 24, stop at 90% (product owner, 2026-12-23), resets Dec 24 at 12 pm.
- `C:/t/slimfetch/wt84` holds job 89's uncommitted work. Leave it alone.

## Scores on `3b8e7248`

| Set | Backed | Covered |
|---|---|---|
| set32 | 333/375 (89%) | 202/280 (72%) |
| fresh24 | 145/195 (74%) | 108/277 (39%) |
| dev24 | 250/290 (86%) | 123/300 (41%) |
| pb36 | 623/697 (89%) | 394/593 (66%) |
| **Open sets** | **1351/1557 (87%)** | **827/1450 (57%)** |
| hold, totals only | 81/96 (84%) | 47/135 (35%) |

By hand: 51 of 60 random solid steps right on `e988a64c` (85%, 95% range 74% to 92%). No hand check was made on the final code.

## The six code jobs, all settled

| Job | What | State |
|---|---|---|
| 139 | Steps run the way KEGG draws them; "[name]" is "name" | merged, `39387032` |
| 141 | The first "done" with loose ends gets one more turn | dropped: live on two rows the model said done again, 0 gained (ERRORS A134) |
| 143 | Reactome records dropped in silence, or solid without an enzyme | merged, `b11da089` |
| 144 | A module shortcut counts only when the product comes from that input | merged, `5ced4ae5` |
| 145 | A cofactor that is the pathway's own subject | merged, `7c257031` |
| 146 | The search loop's gene check reads EC only: measure first | measured, not built: 7 right against 4 wrong (ERRORS A138) |

## Round of 2026-12-24 (product owner), closed

| Job | What | State |
|---|---|---|
| 147 | The search loop ends early: what would code find if it searched the loose ends? | measured: code adding steps by itself brings mostly noise (best rules 23 known to 271 others, 4 to 18); the model picking from the list could give about 34 known to 212 others |
| 152 | At the first stop with calls left, code searches the loose ends once and the model picks | stopped by a safety filter before any edit, not tried again; waits for Angad. The brief is `C:/t/slimfetch/j152/JOB.md` |
| 148 | A connected step of a neighbouring pathway is not wrong; only a random one is | merged, `3b8e7248`: covered 802 to 827; of 43 raised steps the reviewer reads 36 right, 4 wrong, 3 unclear |
| 149 | Reactome: placeholder enzymes, and ids the loop or extend adds | dropped: 0 of 8 loop steps lack an enzyme gene, no saved row changes, and the three rice steps it dashes are right (ERRORS A140) |
| 150 | The KEGG map listing with the brief of job 128 | built, not merged: it offers fewer known steps than now (80 to 48 on 48 rows), and its join rule loses a right step. Branch `slim/fetch-j150` |
| 151 | The map listing, simple form: show every reaction with a gene | stopped by a safety filter before any edit. Not tried again; waits for Angad |

Next: the paper runs, in a separate session that Angad starts. Frozen tree of the final code: `C:/t/frz-3b8e`.
Command, one or two pathways at a time: `bash C:/t/fast/par2.sh <rows.txt> C:/t/fast/<out> C:/t/frz-3b8e 2`. `row.sh` stops by itself at 80% weekly usage, below the 90% stop. Usage is already past that, so wait for the reset or change line 10 of `row.sh`.

The KEGG map listing (jobs 128, 150, 151) is stopped. A safety filter stopped it twice (128 and 151). Do not retry or reword it; Angad decides.
Not merged, not one of the six: job 100, native tool calls, branch `slim/fetch-j100`. Its test is 10 recorded turns in both forms, about $0.02.

## Open faults that need no model, all small

- "BHB" beside "(R)-3-Hydroxybutanoate" in set32 ketone, so R7 repeats R23.
- set32 ketone draws the enzyme OXCT1 as a molecule.

## Already tried and dropped, do not repeat

A89, A92 and A107 in `slim/ERRORS.md`, and dashing paper steps with no enzyme (`HAND_CHECK_2.md`).

## Decisions for Angad

The 12 questions are in section 12 of `OVERNIGHT_TESTS.md`. The three that move the score most: whether a net step counts when its enzyme does one part, whether steps resting on papers alone stay solid, and whether a step on a neighbouring KEGG map belongs.

## Tools

Replay harness in `C:/t/slimfetch/on/`: `part.sh <label> <tree> <part> 3` replays all rows (about 30 minutes in three parts), `score.sh <label> <set>` scores, `check.py` compares the three outputs, `../j109/cmpfull.py <a> <b> <rows>` lists every changed solid step. The newest label is `j148b`.
