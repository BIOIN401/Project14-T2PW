# Handoff, 2026-12-23

Read this first, then `OVERNIGHT_TESTS.md` (every job, round and test) and `HAND_CHECK_2.md`.

## State

- `slim/loop` is pushed. Last code commit: `e093d124`, frozen in `C:/t/frz-e093`. 519 unit tests pass.
- All 113 saved runs were replayed on it: 0 crashes, and pathway.json, SBML and drawing agree in all 103 open rows.
- One live model request was made (job 100, $0.001). OpenRouter credit is about $0.22. Weekly usage 53%, stop at 80%, resets Dec 24 at 12 pm.
- Not merged: job 100 (native tool calls), branch `slim/fetch-j100` at `6bc8f775`. It reads all recorded replies, but its one live turn did not pass: a valid tool call, with no steps and a search for autophagy on a carotenoid pathway (`OVERNIGHT_TESTS.md` section 8).
- `C:/t/slimfetch/wt84` holds job 89's uncommitted work. Leave it alone.

## Scores on `e093d124`

| Set | Backed | Covered |
|---|---|---|
| set32 | 329/455 (72%) | 207/280 (74%) |
| fresh24 | 149/276 (54%) | 103/277 (37%) |
| dev24 | 264/369 (72%) | 123/300 (41%) |
| pb36 | 614/746 (82%) | 396/593 (67%) |
| hold, totals only | 85/116 (73%) | 49/135 (36%) |

- By hand: 40 of 60 random solid steps right on `a2240fe7`, 36 of 50 on `b7807a08`. Too few to call it a gain.
- 48 unused names, databases only: 16 to 22 of 338 listed steps found solid. That name set (Z) is now used up.

## Next step, after the credit is topped up

1. Job 100: ask about 10 recorded turns in both forms (about $0.02) and compare steps and searches. Merge it only if the tool form is as good.
2. First paid run: Pterine Biosynthesis, human (204) and Lipopolysaccharide Biosynthesis III, E. coli (120):
   `bash C:/t/fast/par2.sh C:/t/slimfetch/j92/live.txt C:/t/fast/<out> C:/t/frz-e093 2`
3. Then the causes that need the model: a gene for the EC number taken as proof of the exact reaction, steps of another pathway, and organisms the paper names only in ordinary words.

## Open faults that need no model, all small

- One compound under two names in one step (3 steps in 2 rows), and "BHB" beside "(R)-3-Hydroxybutanoate" in set32 ketone, so R7 repeats R23.
- set32 ketone draws the enzyme OXCT1 as a molecule.
- pb36/4 r74 to r77 and r79: one compound is named "Adenosine + Orthophosphate" (search loop, `llm/agent.py`).
- set32 heme r27 and r35 join coproporphyrin III with coproporphyrinogen III.
- "Prevotella copri" gets no NCBI match.
- A joined step keeps the enzyme of the record it did not follow (ADPGK on pb36/1 r52).

## Already tried and dropped, do not repeat

A89, A92 and A107 in `slim/ERRORS.md`, and dashing paper steps with no enzyme (`HAND_CHECK_2.md`).

## Decisions for Angad

The 12 questions are in section 12 of `OVERNIGHT_TESTS.md`. The three that move the score most: whether a net step counts when its enzyme does one part, whether steps resting on papers alone stay solid, and whether a step on a neighbouring KEGG map belongs.

## Tools

Replay harness in `C:/t/slimfetch/on/`: `part.sh <label> <tree> <part> 3` replays all rows (about 30 minutes in three parts), `score.sh <label> <set>` scores, `check.py` compares the three outputs, `../j109/cmpfull.py <a> <b> <rows>` lists every changed solid step. The newest label is `end`.
