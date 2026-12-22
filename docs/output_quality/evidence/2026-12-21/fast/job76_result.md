> Added by the main session: the same prompt and lists with claude-sonnet-5.5. dev24, all picks: +37 found, +203 extras (gemma +30, +195). New reactions only:
> +26, +78 (gemma +17, +118). fresh24 stopped at 7 of 24 rows for lack of OpenRouter credit; see ERRORS A57. This report was not reviewed by a second reader.

# Job 76: choose single steps from the maps with the model (measured, not built)

No code change, no commit. Worktree clean at a81aafd8. Unit tests 370 passed, 0 survivors. No live pipeline run.
Hold rows and .env not opened (settings via `config.load`). KEGG about 770 live requests at 1 a second, no 403.
Model google/gemma-4-31b-it, temperature 0: 664 calls, 3.21M prompt and 16k answer tokens, $0.42 (all runs).

## fresh24, one run, prompt frozen before it (frozen.txt, SHA-1 d3c36e87, 2026-12-22 11:24)
| use | found of 277 | extra | change |
|---|---|---|---|
| base (ck72) | 96 | 212 | |
| pick (add chosen new and dashed) | 125 | 419 | +29 found, +207 extra |
| drop (unchosen map steps dashed) | 82 | 189 | -14 found, -23 extra |
| both | 111 | 398 | +15 found, +186 extra |

## Verdict
Do not build. The pick adds 1 found step for 7 extras on unseen names, 5 on dev24 plus pb36 tuning. Neither build
condition holds: found >= extras fails; "two uses raise found and lower extras" fails (tuning -41 found, +205 extra).

## Part 1, no model (candidates: gene of the organism, not already solid)
dev24 + fresh24, 371 gold steps not found. "Either way" counts a match in either direction.
| rule | candidates | absent gold, as written | either way | either + our dashed |
|---|---|---|---|---|
| read (maps we read) | 59 | 5 | 5 | 33 |
| looked (name search) | 195 | 18 | 22 | 50 |
| cpd2 (2+ solid compounds) | 9036 | 90 | 111 | 132 |
| title word | 1010 | 35 | 36 | 60 |
| linked | 2681 | 26 | 29 | 52 |
| all | 10601 | 105 | 128 | 147 |
| dashed only | 725 steps | 0 | 0 | 32 |
Over the 60 line, so part 2 ran with "all". pb36 tuning: 224 absent, all 64 either way (105 with dashed).
set32: 74 absent, all 18 (36 with dashed). So the ceiling is far below job 75's 191 "MAP" steps: with a gene filter and
this scorer only 128 of 371 are reachable on new names. Candidates that are gold: about 1 in 75.

## Part 2
One call per 80 items. List: new candidates, our map-only solid steps and our dashed steps mixed; other solid steps
given as context. Steps are scored as if solid. Per set, frozen prompt:
| set | base found/extra | pick | drop | both | pick-all (control) | solid steps base -> pick | rows passing base -> pick |
|---|---|---|---|---|---|---|---|
| pb36 tune (672) | 448/334 | 486/475 | 356/258 | 396/399 | 545/7918 | 807 -> 1033 | 14 -> 16 |
| dev24 (300) | 110/260 | 140/455 | 91/205 | 121/400 | 176/5927 | 373 -> 609 | 7 -> 10 |
| fresh24 (277) | 96/212 | 125/419 | 82/189 | 111/398 | 156/5319 | 318 -> 584 | 7 -> 11 |
| set32 (289) | 215/237 | 231/414 | 191/195 | 207/372 | 246/6652 | 515 -> 730 | 28 -> 31 |
| all | 869/1043 | 982/1763 | 720/847 | 835/1569 | | | |
By kind of pick (all four sets): new reactions +37 found, +382 extra (1:10, no better than whole maps);
our own dashed steps +76 found, +338 extra (1:4.4). Unchosen map steps: -149 found, -196 extra, so the choice
barely separates right from wrong among steps we already draw.
Per row: `m_a_{pb,dev,fresh,s32}.out`. Calls: pb 114, dev 85, fresh 78, set32 97, none failed.

## Stability (dev24 twice, new calls)
pick +30/+195 then +28/+197; drop -19/-55 then -21/-59. Picks 315 and 308, 255 the same (Jaccard 0.69).
The direction field was almost unused (20 "r" among 1394 picks).

## 40 picked extras, seed 76, read by hand (one reader, KEGG map membership as the reference, no literature)
13 real step of this pathway, 18 real but of another, 9 wrong (sample.out, numbering there).
right: 6 7 11 12 14 20 21 23 26 28 30 34 35. other: 1 2 4 5 10 13 15 16 17 18 19 22 24 25 27 33 37 39.
wrong: 3 (direction), 8, 9, 29, 31, 32, 36, 38 (direction), 40.
Picked extras in all: 718 distinct items (336 dashed, 382 new).

## Dead ends (tuning only, offline filters on the picks)
- A looser prompt (prompt_b.txt): pb +54/+308, dev +44/+383. More of both, worse ratio. Not used.
- Keep new picks only on a title-word map: dev +9/+27, pb 0/+7 (fresh 0/+13, set32 +1/0). Not stable.
- Keep new picks that touch 1 or 2 solid compounds, or sit on a read or looked map: none near 1:1.
- Limits: added steps reuse our compounds by KEGG id or name, without the pipeline's id lookup; candidates need a full
  EC with a gene (no KO check); prompt tried in two forms; one model.

## If anyone builds it later
A model-chosen step from a map that is not the pathway's own could not be solid under the one rule of job 58 (A41)
without a PO ruling; dashed it adds nothing to the score.

## ERRORS row (text, not committed)
| A57 | Choosing single reactions from KEGG maps with the model does not pay | Job 76 (not built): on fresh24, frozen prompt, 96 -> 125 of 277 found, extras 212 -> 419; dev24 + pb36 tuning +68 found, +336 extra; new map reactions alone 1 found per 10 extras, our dashed steps 1 per 4.4; dashing unchosen map steps loses 149 found to remove 196 extras. 40 extras read: 13 right, 18 other pathway, 9 wrong. Only 128 of 371 absent steps (dev24, fresh24) are gene-backed reactions of any candidate map | a name does not fix a reaction list: PathBank's choice among real neighbouring reactions is not recoverable from name, organism and equations with this model | nothing shipped; scripts in `C:/t/slimfetch/j76/` | open |

## Scripts (`C:/t/slimfetch/j76/`)
c76.py (cache, rows, candidate rules), part1.py (table 1), pick.py (calls; prompt.txt = prompt_frozen.txt), measure.py
(variants), slice.py (filters), look.py and dbg.py (tuning only), sample.py, stab.py, run.sh (bounded wrapper), chain.sh.
patch_m.py and patch2.py are one-off edits to my own scripts. A first scoring pass had added new picks with empty
sides (reaction entries not loaded); found and fixed before any number above.
