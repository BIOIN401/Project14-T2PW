# Job 252: a chain picture for every pathway, with every confirmed step

Commit be0521a1 on slim/fetch-j252 (from f563e1c4). Not pushed. No model call, no live run. Labels are AI-made.

## The fault, shown
The base tree (git archive of HEAD into `basetree/`) drew the 15 rows of `list.txt`: overview.svg only for rows 13, 14, 15 (`base/NN/`).
None of the 12 drawn rows gets one. Cause: `out/overview.py` `route_steps`, `solid <= OVERVIEW_ABOVE (25) or len(ids) < 2` returns None;
and `chains` only ever got the main route, so other confirmed steps were never drawn.

## What changed
- `out/overview.py`: the limit is gone (2 confirmed steps). Main route, then `further()` chains, longest first. Single steps (and confirmed
  transports) two to a row. `meets()` says in words where a further chain leaves or meets one drawn before. `organic()` keeps a
  carbon-free molecule off an end while that side holds one with carbon. Neighbour steps say "neighbour pathway".
- `out/describe.py`: 2 lines added, 1 removed (`_way` uses `organic`).
- `tests/unit/test_j227.py`: updated, two new tests.
- Lines: t2pw_slim +136 -45 (the brief said about 35: it was not met; meets, transports and the packing are the extra). tests +34 -14.
- `tests/unit`: 709 passed, 0 surviving processes, on the final code.

## Marks (M3 and M4 are for the blind reader and are not judged here)
| Mark | Result |
|---|---|
| M1 | 15 of 15 (`check.py`, from pathway.json and the drawn SVG). Also 77 of 77 on the whole pool and the big ones |
| M2 | 0 changed bytes: pathway.sbml, pathway.svg, pathway.json as saved by the run, 15 rows, base tree against new tree. Saved row files hashed before and after: unchanged |
| M5 | 0 (182 chain end boxes, 32 description ends, on the 15; 0 of 706 and 159 on all 77) (`ends.py`) |
| M6 | pass. w05 0.066 s, 3678 px; p03 0.042 s, 3119 px; pb36_6 0.088 s, 4479 px (svg() timed alone) |

## Solid steps
The model, pathway.json and SBML do not change: 0 gained, 0 lost. Nothing to label right or wrong.

## The read folder
`read/NN/chain.png`, `map.png`, `read/questions.txt` (24), answers in `key.json`. List written first (`pick.py`, seed 252).
- Rows 01 and 04 have no saved pathway.svg (replay folders). Their map was drawn by the unchanged drawing code into `out/NN/`.
- **The even split could not be met as written.** 10 of the 12 rows have no main route in the file. There the first (longest) chain stands in.
  Split: 2 main route, 12 first chain, 10 further chains. 12 "become", 12 "after step". `key.json` marks each.
- Some questions fall back to a looser rule when a row has few unambiguous ones (a molecule also used by a dashed step, or a step that
  runs both ways). Row 11 Q2 is one.
- I did not open any picture in `read/`. I opened one other render, w05 (`look/w05.png`), to check the layout.

## Other output that moves
description.md: 7 of 77 rows differ, in the glance sentence only. H2O, H+, H(+) or H2O2 leaves "starts from" or "ends in"
(`desc_base/` against `desc_new/`, files 55, 65, 66, 69, 70, 71, 74).
Picture count on the 77: 3 before (about, by the old rule), 77 now. 24 of the 77 have a main route.

## Seen on w05, not changed
- A carrier with carbon can still be an end box (R13 starts from ATP). The brief ruled out a "most carbon wins" rule.
- A second main route is not headed as main: its steps are among "Other confirmed steps".
- The "from X, made in" line gets long for a hub molecule (L-Glutamate, seven step numbers).

## Not done, needs a file outside the brief
- `slim/README.md` line 25 still says overview.svg is drawn above 25 solid steps and holds the main route alone. It is now wrong.
- No `slim/ERRORS.md` row: the brief gives no number.

## Scripts
`pick.py`, `edit.py`, `edit2.py`, `edit3.py`, `draw.py`, `check.py`, `ends.py`, `read.py`, `pool.py`, `desc.py` in this folder.
