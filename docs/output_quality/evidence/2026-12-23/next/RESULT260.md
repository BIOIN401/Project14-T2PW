# Job 260: the molecule in a chain's end box

Branch slim/fetch-j260 from 080f92c8, commit f266c03d. Not pushed. No model call, no live run. All labels and counts here are AI-made.

## Cause
`out/overview.py`, `chains()`, inner `end()` (line 153 at 080f92c8): an end box took the title's molecule that joins another step,
else the first listed that joins, else the first listed. Nothing looked at the box across the arrow. p_6 R20 (ATP + CDP gives
ADP + CTP): both outputs are currency, both stay candidates, ADP is listed first.

## What it does now
`choose()`: the title's molecule. Else, among candidates that keep at least as much of the other box's carbon as the first listed,
the one with the nearest formula (carbon count first, then the other elements but hydrogen). A missing formula leaves the first. A
box without carbon does not choose among molecules with carbon. Joins between two steps are unchanged.

## How it differs from the brief's order, and why
The brief: title, then "another confirmed step uses it", then formula.
- That order (first try): 131 boxes changed, many plainly worse (a co-substrate wins because it is used elsewhere).
- Formula first, "used elsewhere" only on a tie: that step decided 2 of 355 boxes, so it was removed.
- Nearest carbon count alone let large CoA esters win; most shared carbon first let them win too. The carbon floor plus nearest count
  is what is committed.

## How often each part decides (144 pictures, 355 boxes with more than one candidate)
| part | boxes |
|---|---|
| title | 26 |
| formula | 251 |
| formulas tie: first listed | 10 |
| no formula: first listed | 66 |
| other box has no carbon: first listed | 2 |

## Marks
| mark | result |
|---|---|
| M1 | 4 of the reviewer's 5 boxes change: pb36_6 R20 and p_6 R20 to CTP, p_5 R32 to AMP, s_heme R15 left box to Fe2+. p_5 R33 keeps ADP: Ap3A gives ADP and AMP, both are products. For the reviewer to rule |
| M2 | 76 boxes change. Sheet: `C:/t/slimfetch/j260/sheet.tsv`. Not labelled by me |
| M3 | 144 of 144: every confirmed step once, every input and output named; joins changed 0; step order differs 0 |
| M4 | 0 false notes by a copy of the 258 reviewer's scan (2 "CLAIM?" lines, the same 2 before the change, a name with angle brackets) and by my 258 check |
| M5 | 15 rows, base against new: pathway.json (before and after drawing), pathway.sbml, pathway.svg and pathway.html 0 changed bytes (75 files); overview.svg differs on 8 of the 15 |
| M6 | 717 passed, 0 survivors |

The reviewer's scan was copied to `j260/judge.py` and reads my 258 row list (144 pictures), not his.

## Known doubt on M2
- p_26 R11, the brief's own row 10: the main route's left box goes from phenylalanine to BH4, so both boxes are now the cofactor pair.
  I think this is worse. R11 is a single step open on both sides: the input is judged against the first listed output
  (dihydrobiopterin), and BH4 is nearer to it than phenylalanine is (same carbon count, fewer other differences).
- Two other variants for a single step open on both sides (keep the first input; let the first input lead) fix p_26 and lose s_heme
  R15 (back to oxygen, and water as product), and pick worse in other rows (L-tryptophan to glyceraldehyde 3-phosphate). Not kept.
  The assumption that failed: formulas alone can tell the main pair when both sides are open. A redox or cofactor pair is always the
  closest pair by formula.
- Folate and sulfur rows (s_folate R4 and R7, w04 R35) look doubtful to me: a split into two halves is not settled by carbon count.
- My guess is that more than 1 in 20 of the 76 may be called worse. That is a guess, not a label.

## Row 10 of job 255 (phenylketonuria, p_26): where it is decided
- Which steps are the main route: `out/route.py`. `run.main_route` in pathway.json says routes `[["r11"]]`, from the model
  (`choose()` asks, `check()` cuts). So the main route is that one step.
- Which molecule stands in its boxes: `out/overview.py`, not route.py. Before this job the arrow end held dihydrobiopterin, because it
  is listed first and r10 takes it.
- route.py's part in that: `_links` does not treat BH4 or dihydrobiopterin as carrier, currency or recycled, so they count as joining
  r10 and r2. Not repaired here.

## Not covered
- g_39 (row 04 of 255, NAD made, box shows L-glutamate): NAD is dropped from the box as a carrier by `ends()`. No rule in this job
  can put it there.

## Lines
This job: t2pw_slim +30 -23, tests +9 -1. overview.py is 399 lines (limit 400). About 10 of the changed lines only shorten
code elsewhere in the file to make room. No ERRORS.md row: the brief gives no number.

## Scripts (in C:/t/slimfetch/j260)
count.py (pictures and rule counts), sheet.py, m3b.py, m1.py, judge.py (M4), var.py (which clause of the rule matters), unit.sh;
draws for M5 by j255/draw.py into draw_base and draw_new.
