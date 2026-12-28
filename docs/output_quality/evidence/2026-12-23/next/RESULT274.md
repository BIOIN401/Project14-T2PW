# Job 274 result: mark 1 is a no on the full map. Stopped.

Commit 1a5a63e9 on slim/fetch-j274 (from 975ddb73), not pushed. All labels and judgements here are AI-made. No model call, no KEGG call.

## Fault and cause
- `out/describe_terms.py` `tag` led with the shortest gene or name. `out/overview.py` `_enzyme` led with the first name, a name before a number.
- Saved old side (`j274/old/`): 700 of 2288 told steps lead with other words than the chain picture, 244 with another entry.

## Change
- `_Text.enzymes` picks the entry for both the text and overview.svg. `tag` says its name, gene, looked-up EC number.
- `_Text.asked` holds the old words for the route question. `uncounted` still counts a looked-up name as its number.
- test_describe.py: one expected string changed on purpose. New test_j274.py. Unit tests: 728 passed, 0 survivors.

## Counted marks (finished files, 217 rows; `check.py`, output `check.txt`)
| Mark | Old | New | Result |
|---|---|---|---|
| Other entry, text against chain picture (2288 steps) | 244 | 0 | pass |
| Other entry, text against full map (653 steps with a "+N more" box) | 247 | 7 in 7 rows | **no** |
| Route prompts changed (192) | | 0 | pass |
| Routes newly cut (213 told) | 14 cut | 14 cut, 0 new | pass |
| Names or EC numbers lost from the page (3720) | | 0 | pass |

- 66 names or EC numbers are gone from description.md itself. They are still on the page (map hover text or lists).
- overview.svg is byte-identical to j264/out/old in all 174 rows that have one, both trees.
- The map was not redrawn: drawing.py and onebox.py are not in the diff. The page is j264's pathway.html plus the new description.

## The 7 map steps
p3_g_29 R2, sc_p_17 R28, sc_p_30 R7, sc_s_aba R23, sc_s_carnitine R2, sc_s_glutathione R10, j223_p02 R28.
Each has an enzyme named by a regulation. `out/onebox.py` `members.sort` prints that one first. The chain picture and the text do not.
Not tried: putting regulated enzymes first in `_Text.enzymes`. It is in this job's files and would move text and chain picture together.
That changes overview.svg, and whether onebox's order would then agree on all steps is not tested.

## Not done
The two reading marks: no read folder, no key, no step pick. Stopped on the failed mark as told.

## Scripts
`edit.py`, `make.py old|new`, `check.py` (with `fix*.py`, which repaired the checker's own tag parsing, not the code), `why.py`, `why2.py`.
