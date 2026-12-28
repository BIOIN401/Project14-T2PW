# Job 275 result: M1 to M7 pass. M8 and M9 wait for the reader.

Branch slim/fetch-j275 from slim/loop (1c853848): d1b6460f (job 274 carried over), a82e9b0f. Not pushed. No model call, no KEGG call.

## Cause
`out/onebox.py` prints first an enzyme that a drawn regulation names. The text and the chain picture did not (7 pool steps).

## Change
`out/describe_terms.py`: `_Text.enzymes` sorts by that, then by onebox's `_first_order` (imported). `_named` repeats which ends of a
regulation the map draws, from `out/drawing.py` and `one_box`. No import gives that part without a change in onebox.py.
overview.py and route.py carry only job 274. Lines against slim/loop: t2pw_slim +57 -13, tests +35 -1.

Ceilings, neither met in the pool: identical steps share one map box (their enzymes are pooled there, not in the text);
a map over DRAW_MAX drops dashed steps and their regulations. If drawing.py changes how it draws a regulation, `_named` must follow.

## Marks (217 rows, finished files; `check.py`, `check.txt`)
| Mark | Result |
|---|---|
| M1 text/chain, text/map, chain/map | 0, 0, 0 (before: 244, 247, 7). Compared on the 653 told and 820 chain-picture steps with a "+N more" box; with one enzyme there is one entry |
| M2 route questions changed, of 192 | 0 |
| M3 routes newly cut, of 213 | 0 (14 cut before and after) |
| M4 names or EC numbers lost from the page, of 3720 | 0. 65 are gone from description.md itself |
| M5 overview.svg, 174 rows | 27 rows have a regulated enzyme on a told step, 7 of them change bytes, all in enzyme words or heights. Others unchanged |
| M6 pathway.svg, .json, SBML | same hashes in three real write_outputs runs (sc_s_glutathione, sc_p_30, p3_g_29), old tree and new. Diff touches no code they use |
| M7 unit tests | 729 passed, 0 survivors |

M5 compares element order, x positions, ids and all words but enzyme words. It leaves out heights (y), since a longer name wraps.

## Read folder
`C:/t/slimfetch/j275read` (QUESTIONS.md, row01 to row10 with X and Y, empty scratch). Key `C:/t/slimfetch/j275/key.json`. New side is X in 5 of 10.
Step picked by code, seed 275 (`pick.py`), among steps whose names differ today. j223_p09 had none: replaced by p3_g_90, the next pool row
after it whose name is free in j271/rank/free.json and is not held by jobs 272, 273 or idea 3.
Pictures are headless Edge screenshots (`png2.sh`). Labels and judgements are AI-made.

## Scripts
`edit.py`, `make.py old|new` (old tree `j274/old`, the code of slim/loop), `check.py`, `real.py`, `pick.py` (`ed.py` added the replacement), `png2.sh`.
