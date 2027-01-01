# Job 427: is the backed-share mark fair to additions? (saved runs only, no code change, no commit)
Usage reading: not taken (no pipeline run; only scorer reruns on cached KEGG). Scripts: score.py (copy of j424/score.py, rows to j427/rows),
pair.py (pair.out, pair3.out), cat.py (cat.out). Step labels come from the records in j423/RESULT.md and j425/RESULT.md.

## Ruler note
All 8 runs (b1 k1 b2 k2 b425a f425a b425b f425b) were rescored today with the new-ruler scorer (wt405 backed.py, KEGG cache only) into j427/rows,
so both sides of every pair use one ruler. These numbers are higher than job 424's rows for the same runs (row 518 on b1: 4 backed then, 7 now),
so the KEGG cache or scorer changed after job 424 wrote its rows. Do not mix j424 and j427 rows. Some 518/519 rows miss 1 uncached KEGG request (cannot, never backed).
Old-ruler totals (j413 rows): 423a 74.7 to 74.1, 423b 75.6 to 74.6, 425a 74.7 to 74.1, 425b 75.6 to 75.1.

## Shares, new ruler (backed / solid)
| pair | base | fix | change |
|---|---|---|---|
| 423a (b1 to k1) | 264/340 = 77.65 | 267/344 = 77.62 | -0.03 |
| 423b (b2 to k2) | 271/344 = 78.78 | 268/342 = 78.36 | -0.42 |
| 425a | 264/340 = 77.65 | 265/344 = 77.03 | -0.61 |
| 425b | 271/344 = 78.78 | 273/349 = 78.22 | -0.56 |

## Every changed solid step (a record, b species gene, c main set; p pass, f fail, c cannot)
| pair | step | scorer | backed | label |
|---|---|---|---|---|
| 423a,b | 501 R07887 (OPC8-CoA ligase, ath K10526) | ppp | yes | right |
| 423a,b | 518 R11670 | ppp | yes (new ruler) | right |
| 423a,b | 518 R11672 | ppp | yes (new ruler) | right |
| 423a,b | 518 R11665 | p c p | no (b cannot) | right (KEGG module, smw ortholog; row has a missed KEGG request) |
| 423a | 501 R05759 jasmonate to methyl jasmonate | p p f | no | real but another pathway |
| 423a | 501 base r53 OPC4-CoA + acetyl-CoA to 3-oxo-OPC4-CoA, LOST | f p p, no record | no | unclear (reverse of a thiolase step; a fails). job 423 called this "0 lost": its diff keyed on names |
| 423b | 501 six beta-oxidation halves R07889..R07898, LOST | ppp | yes | right (loop stopped early, job 423) |
| 425a | 401 glutamine synthetase, glutaminase (2 steps) | p p c | no (c cannot) | right |
| 425a | 525 G6P to gluconolactone 6P | ppp | yes | repeat of r6 |
| 425a | 525 gluconate + ATP to 6PG (RHEA:19433) | p p f | no (c fail: not in main set) | right |
| 425b | 411 CDP-choline + DAG to PC (R01321) | p f p | no (b fail: EC 2.7.8.2 vs ath genes filed under 2.7.8.1) | right, scorer mismatch |
| 425b | 504 phylloquinone to phylloquinol | ppp | yes | unclear (redox of the finished product) |
| 425b | 513 glycogen synthase (n to n+1) | p p c | no | repeat of r12 |
| 425b | 513 glycogenin chain elongation | c p p | no (a cannot) | right |
| 425b | 513 r15 glucosylglycogenin replaces base r13 | p p c vs p p f | unbacked both | right, same step (a swap, net 0) |
| 425b | 525 alpha to beta G6P | ppp | yes | right |

No added step is wrong by its record. Steps the scorer fails (f) are right by the record or unclear, none is labelled wrong.

## What each category does (cat.py: undo the steps of one category in the fix run)
| pair | undo right-unbacked | undo repeats | undo other pathway | undo unclear | undo right-backed | undo every unbacked addition | base |
|---|---|---|---|---|---|---|---|
| 423a | 77.84 | | 77.84 | 77.39 (the lost step) | 77.42 | 78.07 | 77.65 |
| 423b | 78.59 | | | | 78.55 (net of 3 gained, 6 lost) | 78.59 | 78.78 |
| 425a | 77.71 | 76.97 (a backed repeat) | | | | 77.71 | 77.65 |
| 425b | 78.67 | 78.45 | | 78.16 | 78.16 | 78.90 | 78.78 |
Reading:
- 423a: no fall at all on the same ruler (-0.03). The old-ruler fall was the 518 steps not yet backed (ruler gap, job 424).
- 425a, 425b: the fall is the added steps the scorer cannot back, all right by record or repeats. Removing them puts the share at or above base (77.71, 78.90).
- 423b: the fall is the loop's early stop, 6 backed right steps lost (job 425 arm exists for that), not anything wrong that came in.
- A backed repeat helps the share (425a repeat is backed). A repeat that is unbacked (425b) hurts it.
- Wrong steps in any of the 4 pairs: 0.

## Verdict
The share falls only through right steps with thin evidence (part b or c cannot or fail), repeats, an other-pathway step and unclear steps, and in 423b through 6 right steps lost. No wrong step came in. The mark punishes any addition whose scorer evidence is thinner than the current average (about 77 to 79 percent): with a base this high any batch of unbacked additions lowers it, however right they are. The mark needs fixing, not the code of jobs 423 and 425 (job 425 still misses its other marks: pieces 37.5 to 38.5, and 501's halves are not back).
Of the unbacked additions, several are scorer faults not pipeline faults: 411 r27 (part b fail from EC 2.7.8.2 vs genes under 2.7.8.1), 525 r9 (c fail, main set), 518 r3 (b cannot).

## A fair mark (for Angad; STANDARD.md not changed)
Pass when (1) no step solid in the fix run and not in the base run is judged wrong by its record (a part a fail or a record showing another direction or organism), (2) backed steps in the fix run are not fewer than in the base run on the same pairs (count, not share), and (3) the share is taken over judgable steps only (a, b and c all pass or fail, cannot left out), or reported beside the count with a tolerance of about 1 point, since a drift of 50 steps each way between equal runs moves it more. A count of backed steps lost, each with a reason, would replace the share as the gate.
Not checked: why row 518 backed counts rose between job 424's rows and today's rescore; the 519 missed request; pair 425b's 411 r22 (base) against r27 (whether a swap: net counts say added).
