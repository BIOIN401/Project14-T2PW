# Job 247: the main route may run through a dashed step, clearly marked

Commit 13b11cd6 on slim/fetch-j247 (from 87a519bd). Not pushed, not merged. No labels yet: M1 and M2 wait for the reviewer.

## Taurine: why repair D broke it
- Cached reply: routes `[[r2, r6], [r2, r6, r3]]` (`C:/t/fast/j239/base/runs/r19`).
- r2, r6 go L-cysteine to hypotaurine. r3 is L-cysteate to taurine and takes nothing r6 makes.
- At 87a519bd `out/route.py`, `check()` keeps `best = max(parts, key=len)` and drops a second route when `set(best) <= set(out[0])`.
  D sets `best` to all the ids, so the guard no longer fires and the first route plus a loose r3 is told as a second route to taurine.
- General condition, built: a route after the first is judged only by its parts that add a step. A lone new step after a gap is no route.
  Taurine now reads as before.

## The 5 unclear rows of D
| row | what it is now | what it would need |
|---|---|---|
| w03 cholesterol | unchanged (its second route added one lone step) | its fault is steps written backwards, not a cut |
| uracil | gap marked R15 to R21, although carbamate passes between them (the link rule drops it) | a join on a shared molecule (job 244's repair E). Not built |
| glycine and serine | lone glycine to serine step told after a gap | a label |
| retinol | beta-carotene to retinal, gap, retinol to retinal (two sources of retinal) | a label |
| trehalose | R12 is written G1P to G6P and told as written, between gaps | a label |

## What was built
- `check()` keeps every part the model named, in order. Unjoined neighbours go to `run["main_route"]["gaps"]`. An unknown id is left out
  (before, it cut the route).
- A dashed step that repeats a confirmed step's change (two different molecules shared, in and out) is replaced by that step.
- The question lists shown steps that are not scope neighbour, dashed ones tagged "not confirmed". One prompt rule added (j247-route-3).
  Fallback is still the longest confirmed chain.
- Data: `routes` stays each route's longest confirmed stretch (what the full drawing marks; `drawing.py` not edited). `told` and `gaps` are
  added only when more is told. A route with no dashed step and no gap is stored as before.
- Words: description glance, steps, gap sentence, count line; overview step label, gap line, caption count.
- "Its steps are all joined" is not said when the route has a gap or a dashed step. Pieces and product stop lines count confirmed steps only.

## Part A alone, free
- 121 saved replies of job 244: 103 descriptions identical, 18 changed (15 names). All 18 have a listed gap.
- On the 30 test rows: 0 changed.

## Part B, 30 test rows
- Pool: 30 eligible names, so seed 247 only ordered them. All were used. List in `list.txt`. 76 names left out (215 ids, 221, 223, 224,
  244 fresh and every row check() had changed, j250's 12, names of hold row ids from `j244/routed.json`, no hold file opened).
- Pool folders: `fast/j220_new`, `fast/j239/given`, `fast/live220`, `slimfetch/j222/rn2`, `slimfetch/j228/sc/new`, `slimfetch/j229/sc/after`,
  `slimfetch/j229/sc/base`. Only paths already listed in `j244/routed.json` were used, each checked by `guard.py` before opening.
- Cost: 30 live questions, $0.0067.
- 14 rows changed, all by B (the new question's answer). `read_a/` is empty because A changed nothing.
- 6 rows have a dashed step on the route: 03, 06, 12, 17, 21, 28 (12 unconfirmed steps). Gaps: 06, 12, 18, 21, 28.
- Overviews exist for 5 rows.

## Marks
- M1, M2: not labelled.
- M3: script check over every A and B rendering (`pack.py`): 0 dashed route steps without "not confirmed" in words or picture,
  0 listed gaps without the gap words or line.
- M4: steps, status and SBML are not touched by the code (`choose` writes `run["main_route"]` and a note; `sbml.py` does not read it).
  SBML was not byte compared. **The line "a row with no dashed step on its route and no gap reads as before" FAILS:** rows 01, 02, 04,
  05, 13, 19, 29 have neither and read differently, because the model was asked a new question and answered differently.
- The full map's marked row differs in 9 rows (01, 02, 03, 04, 12, 13, 19, 21, 29). Content of the map is the same.
- A alone on these 30: 0 rows changed, so not decided by the marks.

## Confirmed steps that left a told route (not the file), unlabelled
| row | left | what came instead |
|---|---|---|
| 02 folate | R23, R4 | R22, R25, R18 |
| 05 lipoate | R5, R6 (second route) | nothing |
| 12 thyroid | R3 | dashed R9. The model broke the prompt rule and the repeat check did not see it as the same change |
| 13 CMP-Kdo | R6 | nothing |
| 19 thiamine | R10, R12 | R17 |
| 21 dopamine | R6 | R1, dashed R2 |

A way to make M4's line hold: keep the old question's answer unless the new route has a dashed step. It needs two questions a pathway
(the brief says one), and would leave under 12 changed rows. Not built.

## Readers' folders
`read/NN/`: `pathway.txt`, X and Y description, steps, overview where there is one. Key `key.json` (not in the folder). The words
"not confirmed" show which side is new on 6 rows.

## Checks
- `tests/unit` on 13b11cd6: 713 passed, 0 surviving processes.
- Lines: `t2pw_slim/` +101 -43, `tests/` +55 -3.
- Two old test lines changed on purpose: unknown id is left out, and a broken ring is told whole with its gap.

## Dead end
A first version stored the whole route in `routes` and needed `drawing.py`, which is not in the brief's files. Reverted.

## Scripts (C:/t/slimfetch/j247)
`guard.py`, `common.py`, `taurine.py`, `replayA.py`, `draw.py`, `ask.py` (`ans.json`, `spent.json`, `llm/`), `render.py`, `pack.py`, `diffs.py`.
