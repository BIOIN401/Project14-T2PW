# Job 248: join equal runs. Free test on saved pairs

No model call, no live run, no change in `t2pw_slim/`, no commit. KEGG from cache only (no miss noted). ChEBI ancestors from OLS4 for `pieces2.py` (`anc.json`).
Tree: wt248 (slim/loop 87a519bd) for rules and ruler.

## Marks
- M1 met as written: mean largest gap 2.000 (single runs) to 1.429 (join), gain 0.571; smaller in 3 rows (fresh24_207, r11, r12); in no pair larger than the smaller single.
  **All of the gain is "two tries".** The join equals the better single run in every row (join's own part 0.000). It closed no chain that neither run had.
- M2 met: pieces 1.714 singles, 1.714 join (both counts); no pair above the worse single.
- M3 open: 28 added solid steps in `sheet.md`, plus 1 lost step. Not labelled by the coder.
- M4 met: join(one, two) and join(two, one) give the same solid steps in 13 of 13 pairs; each of the 26 runs joined with itself gives the same solid steps and reaction count.

## What join.py does
`join.py`: ids prefixed for run two; compounds matched one to one (same name and ids, then KEGG, then `same_molecule`, then name key), proteins by UniProt then name, places by key,
transports by cargo and places. Steps are concatenated, then, in run.py's order: `rejoin_late`, `one_way`, `mark`, `dash_unconfirmed`, `join_neighbours`, `join_repeats` (with `fold_dashed`).
Skipped: main route (a model call), UniProt place, Rhea fill, summary marks, checks, enzyme names.
- Solid in one run, dashed in the other: `fold_dashed` decides (the solid step stays, the dashed one goes in as evidence); exact copies of different status are never joined by `rejoin_late`.
- Never solid if solid in neither: dashed steps keep their dash through `mark`, and a clamp after `join_neighbours` takes back any new raise. The clamp fired 0 times.
- To replay the end rules on a finished file, the loader first takes back what the run's last rules did: steps `dash_unconfirmed` dashed are solid again, steps `join_neighbours` raised are dashed again.

## Changed after seeing the first output (`table_first.txt`)
1. The first script did not take back `dash_unconfirmed` before `mark`. A run joined with itself lost 6 and 7 steps (fresh24_207) and 1 (g_18), and M1 failed (join 3.14, fresh24_207 gap 14). That was a replay fault of the script.
2. A run's old `rejoined` list names ids that were used again later. It gave wrong fold lines in `lost.txt`. The list is now cleared on load.

## One solid step lost
g_20 run two r31, 3-indoleacetonitrile to IAA (KEGG R03093, RHEA:45776). Cause (`why2.py`): `mark` runs before `join_repeats`, so both runs' copies count. IAA has 4 solid uses in run two and 5 in the union; 5 is `HUB`,
so IAA stops linking and r31 has no link. General fault of the order. Not repaired. It is also why the g_20 join keeps run one's 14 solid steps and not run two's 15.

## Per pair (run one / run two / join)
| pair | gap | pieces (old = reader) | solid | no place | repeats (script) |
|---|---|---|---|---|---|
| 233 dev24_124 | 1/1/1 | 2/2/2 | 15/14/16 | 3/4/3 | 1/1/1 |
| 233 fresh24_207 | 2/4/2 | 1/1/1 | 10/10/12 | 5/5/6 | 0/0/0 |
| 233 pb36_6 | 0/0/0 | 2/2/2 | 59/58/62 | 21/21/21 | 5/5/5 |
| 233 g_20 | - | 2/1/2 | 14/15/14 | 3/4/3 | 1/1/1 |
| 233 g_18 (not equal) | - | 1/1/1 | 1/1/1 | 1/1/1 | 0/0/0 |
| base r10 | 4/4/4 | 1/1/1 | 2/2/2 | 2/2/2 | 0/0/0 |
| base r11 | 3/0/0 | 1/1/1 | 11/15/15 | 2/3/3 | 0/0/0 |
| base r12 | 5/2/2 | 3/4/4 | 3/5/5 | 1/1/1 | 0/0/0 |
| base r26 | 1/1/1 | 1/1/1 | 42/42/42 | 39/39/39 | 0/0/0 |
| given r10 | 4/4/4 | 1/1/1 | 2/2/2 | 2/2/2 | 0/0/0 |
| given r11 | 3/0/0 | 1/1/1 | 12/15/16 | 3/3/4 | 0/0/0 |
| given r12 | 5/2/2 | 4/5/4 | 5/6/7 | 1/1/1 | 0/0/0 |
| given r26 | 1/1/1 | 1/1/1 | 42/42/42 | 41/41/41 | 0/0/0 |

"Repeats (script)" counts solid steps with the same main molecules (protons and water out, ammonia as ammonium, sides unordered). It misses repeats written with other molecules; the labels decide.
Known steps: the join has as many as the better single run in every row with a list.

## Three runs
No third equal run in the allowed folders (j239 full/given and j241 full are other inputs). `third.sh` is prepared and not run: a third draw of the 7 rows, trees frz-239a and frz-227m, new empty model cache, cap $0.15, cost read before each row.
`join()` takes n paths; `measure.py` would need the third path added.

## Files
`join.py`, `measure.py`, `why.py`, `why2.py`, `counts.py`, `third.sh`, `table.txt`, `table_first.txt`, `rows.json`, `sheet.md`, `lost.txt`, `out/<side>_<row>/pathway.json`. Unit tests not run: no code under `slim/` changed. `slim/ERRORS.md` not touched: the brief gives no number.

## After review
M3 is not met: 18 of 28 right (64%), 8 repeats (29%). The job is a no. See VERDICT248.md.
