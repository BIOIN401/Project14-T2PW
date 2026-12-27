# Job 236, repair round. 67f1b94f..04c0769b, base 7256024c

**Verdict: APPROVE.** The condition of VERDICT.md is met. No blocking finding. Mark 3 (the pictures) is not judged here.

Solid steps gained 0, lost 0: none to label. No step, rule, SBML or pathway.json code is touched.

## The five points of the brief
| Point | Result | How checked |
|---|---|---|
| 1 note | built; true but for one narrow case (note 1) | read, rendered (g_85), all rows |
| 2 line of numbers | right in every row | own closure over 273 saved rows (scan2.py), and in the real SVG of the 5 rows that show it |
| 3 "Part of another pathway." | on exactly the listed steps with scope neighbour: 89 entries in 36 rows | scan2.py; the map fades by the same field (drawing.py 143, 195) |
| 4 steps left out | said in 25 rows, exactly those where the map leaves dashed steps out; the strip with the count was there in all 5 of these that I drew | scan2.py, cmp2.py |
| 5 | "same box" gone, `_wrap` kept, README line 25 names the list | diff |

## The line "Joined only through steps that are not drawn"
| Row | Steps | Written |
|---|---|---|
| g_17 | R10 | yes |
| g_85 | R11, T3 | yes |
| pb36_21 | R1 | yes |
| set32_s_omega3 | R6, R9, R10 | yes |
| w04 | T3 | yes |
| pb36_12, set32_s_glutathione, j224 b_fresh24_208 | r5; r13; r1 | no list on the map, so not written (accepted by the main session) |

All are dashed, none is listed, no other step qualifies. Same steps as the table in VERDICT.md. The coder's 8 steps in 5 rows hold.

## Bytes
Own replay of 26 rows in both trees (base: C:/t/frz-239a, clean at 7256024c), 19 of them rows the coder did not name. 18 with a list, 8 with two views.
- pathway.json, pathway.sbml, description.md, overview.svg: equal in all 26.
- pathway.svg and pathway.html with the list out and the heights put back: the old bytes, 0 bad. The 8 rows with no list: equal files.
- No list text past the right edge (nearest 17.8 px inside). The loaded pathway is the same before and after `under` in all 273 rows.
- 88 rows with a list, 300 steps listed, the same as my own walk of the rule.

## Failure paths (failp2.py, through draw())
| Case | Outcome |
|---|---|
| over 40 steps, with a list | list, left-out sentence, strip and number line all right |
| over 40 steps, nothing to list | no list, map as before |
| no solid step (50 dashed) | no list, map drawn |
| two steps in one box | both listed under the same number |
| markup and a control character in names | well-formed, escaped |
| control character in an EC number (list fails) | map kept, problem line said |
| empty row | no file, said as before |
| transport without cargo | the renderer fails and it is said, before the list is reached: not this job |

## Lines
Repair: t2pw_slim +21 -8, tests +14 -1, README +1 -1. Whole branch: t2pw_slim +163 -0 (apart.py 158, drawing.py 5), tests +122, README +1 -1, ERRORS +1. Nothing more worth deleting.
Unit tests, full: 708 passed, exit 0, 0 surviving. Files under 400 lines, no t2pw import, no environment read, no mocks, no names or ids added (ATP and water are examples in a sentence).

## Notes, none blocks
1. "A shared carrier such as ATP or water is not a join" is not exact when a step has nothing but such molecules: the rule then joins by them. In rows with a list I found one step joined straight to confirmed steps by ATP, ADP
   and water alone (dev24_116 R7) and one joined by such molecules to another dashed step (fresh24_221 R14). Both are rightly left out by the rule. Smallest fix if wanted: add "unless a step has nothing else".
2. "A rule across the list separates groups": "rule" can be read as a regulation. "A line across the list" is plainer.
3. "Joined only through steps that are not drawn" does not say joined to what. "Joined to a confirmed step only through ..." is plainer. The words are those of the brief.
Changing 1 to 3 after reading 2 would change the pictures that were read, so leave them unless the wording is opened again.

## Coder's report
Its numbers hold where I repeated them (steps, rows, unit tests, lines). Left out: note 1; the third row with such a step and no list (b_fresh24_208 is outside its 214).
Time: worst +0.19 s in my single passes, on a loaded machine.

## Not checked
Mark 3, png2 and its draw; hold rows; browser (the list's styling and views did not change since the first review); a live run.
Real drawings of 20 of the 25 rows with the left-out sentence, and of j224 b_fresh24_208, which neither tree finished in 400 s on a loaded machine: those rest on scan2.py, which calls `under` on a stand-in SVG with the drawn ids.

Scripts: C:/t/slimfetch/j236rev/r2/ (scan2.py, rep2.py, cmp2.py, failp2.py, cur2.py).
