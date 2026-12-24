# Handoff, 2026-12-23

Read this first, then `ROUNDS.md` (newest scores and jobs), then `OVERNIGHT_TESTS.md` (every job, round and test) and `HAND_CHECK_3.md`.

## State

- `slim/loop` is pushed after every merge: pull it to be current. Last code commit: `8593f46e` (job 137). 590 unit tests pass.
- Newest replay label: `r3`, all 113 saved runs, 0 crashes, no missed KEGG answer. pathway.json, SBML and drawing agree in all 103 open rows.
- KEGG refusals have stopped for code from `e988a64c` on. Older trees are outside the machine's limit (`ROUNDS.md`, KEGG).
- OpenRouter credit was topped up on 2026-12-23 ($49.79 before the model comparison, as reported by that session). Paid runs: one or two pathways at a time, gemma-4-31b-it.
- Weekly usage 63%, stop at 90% (product owner, 2026-12-23), resets Dec 24 at 12 pm.
- `C:/t/slimfetch/wt84` holds job 89's uncommitted work. Leave it alone.

## Scores on `8593f46e`

| Set | Backed | Covered |
|---|---|---|
| set32 | 315/357 (88%) | 198/280 (71%) |
| fresh24 | 134/181 (74%) | 90/277 (32%) |
| dev24 | 252/292 (86%) | 122/300 (41%) |
| pb36 | 605/678 (89%) | 393/593 (66%) |
| **Open sets** | **1306/1508 (87%)** | **803/1450 (55%)** |
| hold, totals only | 80/95 (84%) | 47/135 (35%) |

By hand: 51 of 60 random solid steps right on `e988a64c` (85%, 95% range 74% to 92%).

## Open jobs (no new ones after these six)

| Job | What | State |
|---|---|---|
| 139 | Steps run the way KEGG draws them; "[name]" is "name" | review found one fault, fixed, second replay running |
| 141 | The first "done" with loose ends gets one more turn | dropped: live on two rows the model said done again, 0 gained (ERRORS A134) |
| 143 | Reactome records dropped in silence, or solid without an enzyme | coder working |
| 144 | A module shortcut counts only when the product comes from that input | coder working |
| 145 | A cofactor that is the pathway's own subject | coder working |
| 146 | The search loop's gene check reads EC only: measure first | measured, not built: 7 right against 4 wrong (ERRORS A138) |

Parked until Angad answers: job 128, the KEGG map listing (`ROUNDS.md`, job 142). A safety filter stopped it; do not retry it under another name.
Not merged, not one of the six: job 100, native tool calls, branch `slim/fetch-j100`. Its test is 10 recorded turns in both forms, about $0.02.

## Open faults that need no model, all small

- "BHB" beside "(R)-3-Hydroxybutanoate" in set32 ketone, so R7 repeats R23.
- set32 ketone draws the enzyme OXCT1 as a molecule.

## Already tried and dropped, do not repeat

A89, A92 and A107 in `slim/ERRORS.md`, and dashing paper steps with no enzyme (`HAND_CHECK_2.md`).

## Decisions for Angad

The 12 questions are in section 12 of `OVERNIGHT_TESTS.md`. The three that move the score most: whether a net step counts when its enzyme does one part, whether steps resting on papers alone stay solid, and whether a step on a neighbouring KEGG map belongs.

## Tools

Replay harness in `C:/t/slimfetch/on/`: `part.sh <label> <tree> <part> 3` replays all rows (about 30 minutes in three parts), `score.sh <label> <set>` scores, `check.py` compares the three outputs, `../j109/cmpfull.py <a> <b> <rows>` lists every changed solid step. The newest label is `r3`.
