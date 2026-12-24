# Handoff, 2026-12-23

Read this first, then `ROUNDS.md` (newest scores and jobs), then `OVERNIGHT_TESTS.md` (every job, round and test) and `HAND_CHECK_3.md`.

## State

- `slim/loop` is pushed after every merge: pull it to be current. Last code commit: `7c257031` (job 145). 601 unit tests pass. The six code jobs are done; a new round (147 to 150) is open.
- Newest replay label: `fin2`, made on exactly this code: all 113 saved runs, 0 crashes, no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows.
- KEGG refusals have stopped for code from `e988a64c` on. Older trees are outside the machine's limit (`ROUNDS.md`, KEGG).
- OpenRouter credit was topped up on 2026-12-23 ($49.79 before the model comparison, as reported by that session). Paid runs: one or two pathways at a time, gemma-4-31b-it.
- Weekly usage 73% on the evening of Dec 23, stop at 90% (product owner, 2026-12-23), resets Dec 24 at 12 pm.
- `C:/t/slimfetch/wt84` holds job 89's uncommitted work. Leave it alone.

## Scores on `7c257031` (final)

| Set | Backed | Covered |
|---|---|---|
| set32 | 317/359 (88%) | 198/280 (71%) |
| fresh24 | 134/181 (74%) | 91/277 (33%) |
| dev24 | 250/290 (86%) | 123/300 (41%) |
| pb36 | 610/684 (89%) | 390/593 (66%) |
| **Open sets** | **1311/1514 (87%)** | **802/1450 (55%)** |
| hold, totals only | 80/95 (84%) | 47/135 (35%) |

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

## New round, opened 2026-12-24 (product owner)

| Job | What | State |
|---|---|---|
| 147 | The search loop ends early: what would code find if it searched the loose ends? | measured: code adding steps by itself brings mostly noise (best rules 23 known to 271 others, 4 to 18); the model picking from the list could give about 34 known to 212 others |
| 152 | At the first stop with calls left, code searches the loose ends once and the model picks | stopped by a safety filter before any edit, not tried again; waits for Angad. The brief is `C:/t/slimfetch/j152/JOB.md` |
| 148 | A connected step of a neighbouring pathway is not wrong; only a random one is | built and replayed: covered 802 to 827, 43 steps raised (34 right, 3 wrong, 6 unclear by the coder); in review |
| 149 | Reactome: placeholder enzymes, and ids the loop or extend adds | dropped: 0 of 8 loop steps lack an enzyme gene, no saved row changes, and the three rice steps it dashes are right (ERRORS A140) |
| 150 | The KEGG map listing with the brief of job 128 | built, not merged: it offers fewer known steps than now (80 to 48 on 48 rows), and its join rule loses a right step. Branch `slim/fetch-j150` |
| 151 | The map listing, simple form: show every reaction with a gene | stopped by a safety filter before any edit. Not tried again; waits for Angad |

Next: the paper runs, in a separate session that Angad starts. Frozen tree of the final code: `C:/t/frz-7c25`.
Command, one or two pathways at a time: `bash C:/t/fast/par2.sh <rows.txt> C:/t/fast/<out> C:/t/frz-7c25 2`. `row.sh` stops by itself at 80% weekly usage, below the 90% stop.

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

Replay harness in `C:/t/slimfetch/on/`: `part.sh <label> <tree> <part> 3` replays all rows (about 30 minutes in three parts), `score.sh <label> <set>` scores, `check.py` compares the three outputs, `../j109/cmpfull.py <a> <b> <rows>` lists every changed solid step. The newest label is `fin2`.
