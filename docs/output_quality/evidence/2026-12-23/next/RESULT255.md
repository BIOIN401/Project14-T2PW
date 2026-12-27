# Job 255: the chain picture again, faults repaired, on unused rows

Branch slim/fetch-j255 from be0521a1, in wt252. Code commit, then a README commit. Not pushed. No model call, no live run. Labels are AI-made.

## Repairs (`out/overview.py`; `describe.py` not touched)
1. Title molecule: every box of it says "product named in the title" (synthesis name and a confirmed step makes it), "start named
   in the title" (used, never made) or "named in the title".
2. Lines under the caption: "No confirmed step here makes or uses X", "... makes X" (synthesis name), or "X ... has no box of its
   own: it goes in at Rn and comes out at Rm".
3. A further chain or single step that meets nothing drawn above says "Shares no main molecule with the steps drawn above."
4. `ends()`: a chain's end box holds no carrier or currency molecule while a main molecule stands on that side.
5. A shared molecule that is not this chain's first or last box is named with the step of this chain where it goes in or comes out.
6. Row 09 of job 252 (g_77): all five steps carry a place line (`row9.py`: Cytosol, Peroxisome, Peroxisome, not stated,
   Endoplasmic reticulum). No place is missing. The reader did read the places. What the chain does not show is the transports
   between them: those in that file are not confirmed, so they are left out. Nothing changed.

## Marks
| Mark | Result |
|---|---|
| M1 | 15 of 15 (`check.py`). Also 77 of 77 on the pool |
| M2 | 0 changed bytes: pathway.sbml, pathway.svg, pathway.json, 15 rows, f563e1c4 tree against this one |
| M3, M4 | for the blind readers, not judged here |
| M5 | 0 faults in 15 (`notes.py`: 15 title boxes, 0 title molecules without a box, 18 unjoined pieces, 224 end boxes). On the 77: 0 faults (76, 8, 55, 700) |
| M6 | w05 0.057 s, 3712 px; p03 0.032 s, 3175 px; pb36_6 0.085 s, 4584 px |

`tests/unit`: 712 passed, 0 surviving processes.

## Lines
Against slim/loop: t2pw_slim +178 -52 (overview.py 393 lines), tests +64 -14, README +1 -1. This job alone: t2pw_slim +83 -48,
tests +31 -1. **"Make the code smaller" was not met**: the file grew by 35 lines. It is 7 lines under the limit of 400.

## The read folder
- Rows: `list.txt` (seed 255, written first). 61 candidates, 6 skipped under 6 confirmed steps on the way to 12.
- `read/NN/X.png`, `Y.png` or `X_1.png` and so on. `read/parts.txt` gives tiles across and down. 1900 x 1500 tiles, 250 px overlap.
  The chain is at true size. The map is at 1.25, because its smallest print is 9 px. Each tile has 120 blank px at the bottom.
- The two kinds look different (light and dark), so a reader can tell them apart whatever the letter. Which is which: `key.json`.
- `read/questions.txt`: 36. Walk of three 7, of two 3, of one 2 (no unambiguous longer walk in those files). Makers 12, none of
  them "none" (7 from the title, 5 from the end of the longest chain). Shared molecule 10, lone step 2.
- Every answer checked again from pathway.json (`verify.py`): 36 checked, 0 wrong. Carriers and currency by the pipeline's helpers.
- In `key.json`, `also_accept` and `runs_both_ways` name steps that run both ways. A marker should allow for them.
- I did not open any picture in `read/`. I opened one test crop, `look/map13_1.png`.

## Worth knowing
- A compound named like the pathway counts as its title molecule even when it is odd: pool row 03 says no step makes or uses
  "gluconeogenesis".
- No ERRORS row: the brief gives no number.

## Scripts
`edit.py`, `edit2.py`, `list.py`, `draw.py`, `check.py`, `notes.py`, `row9.py`, `facts.py`, `questions.py`, `verify.py`, `read.py`,
`pool.py`, `unit.sh`.
