# Job 87 review: APPROVE WITH CONDITIONS (head b3b9eb71, base 9e291810)
The merge itself is right. The stop rule at 4 costs real steps, and that is the product owner's number to settle.

## Measured by me (44 rows, cache only, 0 survivors)
- Stop off: old and new give the same totals, 1100 steps and 341 calls. Solid is 609 in both, not 617: I did not load .env,
  so some paper pages missed the cache. Stop at 4: 1003 steps, 553 solid, 216 calls, as the coder reports.
- Unit tests 400 passed. Lines: t2pw_slim/ +89 -29, tests/ +45 -0. agent.py is 335 lines. No names or ids in the code.
- Merges cleanly with slim/fetch-j86 and slim/loop. All 8 prompt slots of agent-3 are filled by _system(). Merged tree not run.

## The 63 lost solid steps (all read; checked in KEGG, UniProt, Reactome and the cached PathBank steps)
- **37 real**, in the species, in the named pathway, distinct. 11 real but of a neighbouring pathway. 7 copies or broken copies.
- 5 wrong (4 reversed, 1 wrong input). 3 not proven (2 species unclear, 1 cites a record of another reaction).
- Real ones by row: 120 has 10, 207 has 5, 110 has 4, 114 and 217 have 3, 104, 212 and 220 have 2, six rows have 1.

| stop rule | real kept of 37 | calls of 341 |
|---|---|---|
| 4 as built | 0 | 216 |
| 6 as built | 28 | 299 |
| 4, finder calls (pubmed_search, kegg_map) not counted | 21 | 272 |
| 4, finder calls, errors and repeats not counted | 30 | 300 |
| 6, finder calls not counted | 32 | 316 |
| 12 (coder's run) | 37 | 341 |

## Findings
1. HIGH, agent.py:45, 149-152, 174-176. The count follows the brief, but finder calls count as dry though they can never source a
   step. Rows 114, 120, 212 and 216 stop at reply 5 with 0 steps. Fix: MAX_DRY = 12 now (one number). Old prompt only.
2. MEDIUM, agent.py:149. A step that only gains a source counts as dry (15 turns). That is backing, which the new goal wants.
   Fix: also reset when st["joined"] rises. Gain at 4 is small (3 real steps).
3. MEDIUM, agent.py:247-255. A killed or crashed run now leaves a pathway.json. fastscore, pbscore, run_set and the pwml command
   take it as finished. Row resume is safe (it reads the wrapper's json). Fix: scorers also require summary.json.
4. MEDIUM for job 88, agent.py:258, 274. admit sees only the steps before it, at every merge, the last one too. An early step that
   a later one connects is never re-judged. It also skips the steps the loop found. Fix: judge the whole pathway in _merge after _apply.
5. LOW, agent.py:235-245. If a merge raises, notes on base since the last merge are lost, and run.py reads one of them ("LLM call
   failed"). I forced it with a step without evidence; no saved row does it. Fix: copy base notes to pw in run_agent's finally.
6. LOW, agent.py:250-255. With a reader holding the file, Windows refuses the replace: old file stays, .tmp stays, the next merge
   repairs both (tested). The note prints the full local path. Fix: name the error type only.
7. LOW, README.md:43 and 96 still say 600 s and 20.

## Answers
- Start state: restored by deep copy; the stored step is no longer changed. Papers and notes are not doubled.
- Ids: no id moved to another step. In 2 rows r1 gained side molecules under the same id.
- Cost: slowest turn 0.74 s. Merging only new steps would need a second way to raise a step; the rebuild is simpler.
- Count: repeats, empty answers and tool errors all count as dry. A new possible step resets it, so weak steps keep it running.
- Prompt: largest saved row has 88 steps, 86 shown. The list grows from 3295 to 7912 characters, the system prompt is 11944. Fine.
- WALL 1200: the slowest saved row took 1902 s of the 2700 s row limit, so 600 s more fits, with little room.
- Can go: scrub the json text as _log does, which drops the _scrub import and one deep copy (about 3 lines).

## Conditions
Before merge: the product owner's stop number (1), README (7). Before the next scored batch: 3. In job 88: 4.
