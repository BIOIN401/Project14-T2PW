# Review of job 263: REQUEST CHANGES
Diff cdce3812..8c7e1a63. Labels are AI-made. M4 (blind reading) not read and not opened. Own scripts in `j263rev/s/`, drawings in `j263rev/out/`.
The idea holds: bands fall, no step key is lost, SBML and pathway.json are byte equal. Two things printed on the map are false, and both have a small fix.

## My numbers, taken before I read RESULT.md
29 saved rows hold a part and its organelle; 28 draw both (16 of pool E, 7 more the coder ran, 5 he does not name: p_12, p_17, p_3, p_6, s_carotenoid of j228/sc/new).

| Mark | Mine | Against the report |
|---|---|---|
| M1 | pool E: fewer bands in 16 of 16. All 28: fewer in 27, equal in 1 (fresh24_207), more in 0 | agrees |
| M2 | 123 moved reactions and 3 transports, both views: 0 without their part in print | agrees |
| M3 | step and transport keys lost 0, compounds lost 0. g_5: 3 step boxes, 3 step numbers, 3 enzyme names gone from print | report names the enzymes, not the numbers |
| M5 | 0 rows worse, both views | agrees |
| M6 | SBML and pathway.json equal in 29 of 29. 6 rows with no part that the coder does not name: SVG and HTML byte equal. Unit tests 728 passed, 0 survivors | agrees |
Solid steps gained 0, lost 0 in the data (drawing only).

## Blocking
**1. A step the paper puts in the plastid is printed as "stroma (pathway)".** `out/drawing.py:256` takes the word of the first moved key in a box and uses it for the whole box.
The renderer now merges a part's step with its organelle's step (`render.py:372`, `onebox.py:34`), because both have one state. In g_5:

| Box now | Steps | Place in the data | Enzymes | Confirmed | Out of print |
|---|---|---|---|---|---|
| R3 | R3 + R69 | plastid, stated / stroma, inferred | R3: 2, R69: AT2G37500 | both, by different records | R69, AT2G37500 |
| R24 | R24 + R64 | same | R24: 1, R64: 3 | both, by different records | R64, AT1G80600 |
| R26 | R26 + R65 | same | R26: 1, R65: AT1G75330 | both, by different records | R65, AT1G75330 |

All three boxes read "x2 in data" and "stroma (pathway)". The legend calls them identical steps. They are not: place, enzymes and records differ.
The hover of the merged box also loses the line that says the place comes from Plant Reactome.

**2. The legend says something false about 6 stated places.** `drawing.py:262` gives the added badge the class `pbnote`, the grey dashed "place" badge.
Its legend line reads "place: the paper does not say where the step happens". It stands beside a badge for a place that is stated in 6 rows:
23 (R10), g_2, g_17 and g_96, one reaction each, all pool E; p_17 and j223_p02, transport T1 each. Rows 23, g_17 and g_96 are in the reading set.

**3. Silent when the text is not found.** `drawing.py:265` matches the finished SVG by attribute order. With the same group and its attributes in another order `_own` returns the SVG unchanged, no note
(`s/frag.py`, case 1), and `test_j263.py` fixes that silence as correct. The step then stands in the organelle's band with nothing said. No saved row shows it today.
The call at line 381 is also outside the inner `try` that guards `_post` and `under`: if `_own` raises (case 3) both files are lost.

## The fix, tried in scratch
`j263rev/alt.diff`, on 263 merged with 262: the words become a field `own_place` on the step, `render.py` prints it, and it joins the two "identical step" keys.
drawing.py +7 -23 (384 lines), onebox.py +2 -2, render.py +7 -5. `_own` and its regexes go. On 9 rows (06 23 30 g_2 g_5 g_17 g_47 g_96 p07):
bands fall in 9 of 9, M2 misses 0, g_5 keeps its 45 step boxes and every enzyme, stated badges under the false legend 0, area of g_5 0.61 of old.
Unit tests without test_j263: 725 passed, 1 failed for lack of a local database file in the scratch copy (the plain merge fails the same one there). It is a sketch, not reviewed code.
It needs `render.py`, which the brief kept for job 262. So: merge 262 first, then this.
If `render.py` stays closed: (a) in `_own`, when a box also holds a step of the organelle, print the number with the word ("R69: stroma (pathway)");
(b) fold the place the same way in `describe.py:323`; (c) class `badge` without `pbnote` for a stated place; (d) a problem line for each part word not printed, and the call inside a `try`.

## Answers
1. **Yes, something is lost under M3 as written.** The three step keys are still in the box, but three confirmed steps have no box and no number in print, and three enzyme names go to hover.
   `description.md` names the three enzymes (AT1G80600 in its enzyme list, the other two in prose). It does not name N2-acetylornithine aminotransferase or ornithine transcarbamoylase, which the map prints.
   Its enzyme list has no line for R24, R26, R65 or R69 and gives R3 two enzymes where the map says "+2 more". It still speaks of R64, R65 and R69, which a reader no longer finds on the map.
2. Fragile, see 3. A field in the renderer is smaller and sounder. Text not there: silence.
3. Yes, a reader is told something false: 4 reactions and 2 transports.
4. The badge touches are not a finding: 10 of 239 part badges touch a molecule box, against 109 of 1543 place badges in the old drawings. Style changes in 5 of my 28 rows (g_10, g_17, w02, fresh24_207, s_carotenoid).
   **Line crossings rise in 18 of 28 rows, fall in 5, same in 5; 2125 to 2420 in all (+14%).** Pool E: up in 9 of 16, down in 4. The report does not say so.
   Worst by count: 07 (96 to 147, and area 1.39), s_carotenoid (237 to 330), p02 (193 to 241), p_17 (211 to 246), p_3 (112 to 135), g_96 (17 to 30), p07 (14 to 27). Better: g_81, g_2, g_5, 06, p_6. No mark covers this. M4 decides.
5. `PART_OF` is imported from `out/sbml.py`, not copied. The three membrane pairs are not one place for a transport. The SBML keeps such a cargo apart (`sbml.py:167`);
   the drawing puts both ends on one molecule with a loop that says "to inner membrane". No saved row has one, so only the unit test shows it.
   T1 of p_17 and p02 (ER membrane to Golgi membrane) reads "from membrane, to membrane": true, but it says little.
6. +33 -10 against about 15. Two docstring lines were joined to over 200 characters to stay at 400. With the field, `_own` goes and the file is at 384. Otherwise `_own` and `_post` can move to their own file.
7. Merges with slim/loop (its head is the base) and with a46346b2 without conflict. The merged tree draws 9 rows with the same numbers as 263 alone.

## Lines
`t2pw_slim/` +33 -10, `tests/` +48 -0. Within the brief's files. No `t2pw` import, no environment read, no mock, no name added for a row.

## Left out of the report
The step numbers gone from print; the paper-stated plastid steps called stroma; the count of stated places under the false legend; the gaps in the description's enzyme list; the rise in line crossings.

## Not checked
M4. The pictures by eye. The 156 rows with no part: 6 of my own drawn, the rest is the coder's count. Whether the three g_5 pairs are truly one reaction each. No live run, no KEGG request.

## Not proven
None.

## For the product owner
Should one reaction recorded in both the stroma and the plastid be one box or two? The sketch keeps two, as the map did before. One box is fine too, if it prints both numbers and both places.
