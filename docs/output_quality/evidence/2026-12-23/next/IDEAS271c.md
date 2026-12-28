# Job 271, letter c: the figure designer

All readings, counts of "clear" and judgements are AI-made (one Opus reader). Nothing in the repo was changed, no model call, no KEGG request.
I looked at all 24 pictures first and wrote `FIRST_SIGHT.md` before NOW.md or any old idea. Trial pictures: `trial/` (copies of the saved SVGs, edited by `trial.py` and `pfrom.py`).

## What a reader would most want changed, one line each

| Row | Pathway | Most wanted |
|---|---|---|
| t01 | galactose | The map's strip says MAIN CHAIN but also holds R20, R1 and R18; the real main route is R2 and R12 only, and nothing marks it |
| t02 | glutathione | The map's strip says LONGEST CHAIN; the main route R10, R11, R1, R3 lies in two far corners and cannot be found |
| t03 | phylloquinol | The route runs through three bands, starts at the bottom, goes to the top and comes back; no line carries the eye |
| t04 | cysteine | Broken letters in four enzyme names on the chain picture, and one molecule (cysteine) in six boxes that look unrelated |
| t05 | carotenoid | 53 steps of equal weight on one map; the 12 of the main route are lost in the wires |
| t06 | cholesterol | The route jumps from the top band into the cell at R7, while the dashed R6 and R12 go on in a straight line and look like the route |
| t07 | glycerol | The main route R3, R5 is a detour round the edge of the map, and the straight top row R1, R12 looks like the main one |
| t08 | lipopolysaccharide | The map starts reading at a side branch (R12, R11), top left; the route starts at the bottom |
| t09 | very long chain fatty acids | The route is the sixth row from the top, below five side steps of the same weight |
| t10 | aminolevulinic acid | The regulation lines are the loudest thing on the map; the route has no mark |
| t11 | melibiose | The title's molecule is only a small "- Melibiose" on the chain picture |
| t12 | allantoin | The four confirmed route steps lie in three bands among dashed and faded ones |

## Idea 1. Draw the main route as one thick line on the full map

**1. Fault.** No map says which steps are the main route, though the file knows it and the chain picture beside it is headed with it. Seen in all 10 rows with a stored route:
t01 (r2 r12), t02 (r10 r11 r1 r3), t03 (11 steps, r1 to r11 with r12), t04 (r2 r1), t05 (12 steps, r6 to r31), t06 (r11 r10 r9 r7 r4 r2), t07 (r3 r5), t08 (9 steps), t09 (r4 to r7), t12 (r23 r21 r14 r20).
The two "spine" maps do have a marked strip, and it misleads: in t01 five steps stand in it and two are the route, in t02 it is named after another chain.

**2. Change.** After the map is chosen and laid out, as a last step on the finished SVG: the lines, step pills and molecule outlines of the route get one accent colour and about 3 times the weight, with an arrowhead of
fixed size. Only paint: no box, line or label moves, because every line in the SVG already carries its step and its molecule (`data-p`, `data-e`). The pairs of molecules come from `overview.chains`, so both
pictures always show the same route. One legend entry, "thick line = main route". The strip's own caption goes when the route is marked. A dashed step stays dashed.
Files: a small new `out/mark_route.py` (about 45 lines), 2 lines in `out/drawing.py` (380 lines now), a colour for light and one for dark. No change to `render.py`, SBML or `pathway.json`.

**3. Reach.** 10 of 12 see it. I viewed 7 of the 10 marked maps (t01, t02, t03, t05, t07, t08, t09), and in all 7 the route could be followed at once. In t03, t05 and t08 the eye still has to jump between bands, but it now sees where the
pieces lie. t10 and t11 are older runs with no stored route; they gain when run again.
All links of all routes were found on the maps by the trial: 140 of 140 (the first chain of t10 and t11 included).
What it could break: a wrong route becomes louder. Row 102 found the route wrong or partly right in half of 12 new pathways, and A209 right in 12 of 28. The chain picture and the text already say "Main route", so no new claim is made,
but the map repeats it. Second: one more legend entry can add a line under the map (it did in job 270), so the mark must allow that move from the start.

**4. Cheap test, free.** 12 unread saved rows with a stored route and at least 6 drawn steps, fresh blind reader, map only (the chain picture hidden). Question: "write the main route's step numbers in order". Key written by code.
| Mark | Pass | No |
|---|---|---|
| Routes right from the marked map | 11 of 12 | 9 or fewer |
| Routes right from today's map | - | within 2 of the marked map: then it adds nothing |
| Boxes, lines and labels above the legend that move | 0 | any |
| Route links missing a mark, links marked that are not on the route | 0 and 0 | any |
| SBML and `pathway.json` | 0 changed bytes | any |

**5. Closest rows.** 82 (job 225) drew a second full picture with only the route; 84, 114 and 117 (227, 255, 258) made the chain picture; 90 (232) moved boxes. A213 says "the full drawing itself is as before".
None of them marked the route on the full map. It also differs from what sank 267 and 269: nothing goes back into the layout. It is not 247, 266 or 268: it chooses no route.

## Idea 2. Say where a place comes from in true words, and say it small

**1. Fault.** The words "place: from the pathway" (map) and "(from the pathway)" (chain picture) stand at almost every step, and mostly they are not true. Of the 182 confirmed steps in the 12 files, 129 have an inferred place.
In 105 of the 129 the file's own `place_from` names a database: UniProt, Reactome or Plant Reactome. Only 24 come from the steps next to it, which is what the words mean. The hover text gives the true source; the print does not.

| | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | t12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Inferred places, confirmed steps | 8 | 19 | 12 | 6 | 48 | 5 | 2 | 9 | 10 | 9 | 1 | 0 |
| of these from a database | 2 | 13 | 10 | 4 | 48 | 5 | 1 | 5 | 10 | 6 | 1 | 0 |

It is also the most repeated text on the page. t05 prints it 48 times on each picture. In a band headed "Plastid" the tag tells nothing about where. On the map it sits on lines (t09 R7, t03 R2, t08 R10), and on the chain picture it pushes the enzyme one line up when the
place is long (t05 "Chloroplast stroma (from the", "the pathway)", t06, t09).
The legend explains the tag as "the paper does not say where the step happens", which is a third wording.

**2. Change.** One short mark for each source, and one line that explains it. A star for a place from a database, a double star for a place from the steps next to it. The chain picture prints "Plastid*", the map prints the star where the tag stood.
The caption or legend says: "* place from a database record, ** place from the steps next to it; neither is stated by the paper". "place: not stated" and "recorded in ..." stay as they are, because those are the exceptions a reader needs.
Files: `out/overview.py` `_place` and the caption (about 8 lines, the file is at 392 of 400, so the source test goes into a shared helper), and for the map the text swapped after layout, in the same new file as idea 1 or beside it (about 20 lines).
Whoever does not want stars can take the small half: only correct the words, "from a database" or "from its neighbours". That is about 6 lines and mends the untruth, not the clutter.

**3. Reach.** The untrue words: 11 of 12. The clutter: 9 of 12 clearly (5 or more tags: all but t07, t11, t12). Trial maps t03, t07 and t09 are visibly calmer. What it could break: a star is easy to miss, so a reader may take a place for a stated one.
In the trial some stars sit on a line; they need a clear spot next to the step pill.

**4. Cheap test, free.** Two parts. (a) Count by code on all saved open rows how many printed tags disagree with `place_from`. If under 20% disagree, the untruth is small and only the clutter is left: that is a "no" for the wording half.
(b) 10 unread rows, blind reader, two questions a row: "is this step's place stated by the paper, from a database, or from its neighbours", key by code. Pass: at least 18 of 20 with the marks, and the new side easier in 7 of 10. No: under 16, or the old side easier in 3.
0 boxes may move above the legend, 0 changed bytes in SBML and `pathway.json`.

**5. Closest rows.** 103 (245), 122 and 123 (263, 264) are about which place or band a step gets; this moves no step and guesses no place. 126, 128 and 129 (267 to 270) take the number 1 off the lines, another label; the lesson of 270 (change the print after layout) is used here.
The note in `vendor/__init__.py` says job 94 put the true source in the hover text only. I found no row about the printed words.

## Idea 3. On the chain picture, only main route molecules keep the colour

**1. Fault.** Main route and side steps look the same: same fill, same arrow. A side chain that starts from the route starts with a box that looks like a new molecule, and the join stands in a grey sentence above it.
Side boxes that repeat a route molecule: t02 11 of 40 (GSH, GSSG, glutamate; R21 R29 R31 R34 R41 R42 R28), t05 7 of 55 (R9, R22, R15, R48), t04 5 of 16 (cysteine and homocysteine; R5 R7 R75 R76 R18 R19 R20), t07 5 of 7 (R1 R12 R7 R8),
t01 2 of 27, t06 2 of 3 (R5, R1), t08, t09, t10 and t12 1 each.

**2. Change.** Boxes of the main route keep the amber fill wherever they are drawn. All other molecules get a white box with a grey outline. The route's own arrows are heavier. The caption says "coloured box = on the main route". With no route stored, nothing changes.
Systems biology has the same habit: SBGN shades the foot of a node that is drawn more than once. File: `out/overview.py`, about 8 lines (it is at 392, so something must be cut or moved, for example the caption text).

**3. Reach.** The difference is seen in 9 of the 10 rows with a route and side steps. It answers a question ("where does this side chain meet the route?") clearly in 5 (t02, t04, t05, t06, t07) and slightly in 5 (t01, t08, t09, t10 if it had a route, t12).
t03's side chain meets the route only in a line under an arrow, so no box shows it. What it could break: a white box may read as "less sure". The caption must say that every step here is confirmed unless dashed.

**4. Cheap test, free.** 10 unread rows with a route and at least 2 side boxes that repeat a route molecule (count them first; fewer than 20 such rows in the saved pool means the reach is too small: no). Blind reader, two questions a row, "which side steps use or make a main route molecule",
with the grey sentences hidden on both sides so that the colour is tested and not the text. Pass: 18 of 20 and the new side easier in 7 of 10. No: under 3 more right answers than today's picture.

**5. Closest rows.** 116 (257, "also at R11") does this with words on the map, not on the chain picture. 114 and 117 (255, 258) gave the chain picture its grey sentences. H8 is about which molecule an end box holds. None is about colour.

## Order

1, then 2, then 3. Ideas 1 and 3 give one rule for both pictures (what is on the route is coloured), so 3 is best done after 1 has passed. Ideas 1 and 2 share one step after the layout; test them apart.

## Seen, not ranked

- **Print size.** By my sum the map's 12 px text would print at about 1.3 pt in t05 (4,567 px wide) and 1.8 pt in t03 on a page 180 mm wide; the chain picture's 14 px at about 3.8 pt. Nature's figure guide asks for 5 to 7 pt. No label change cures that; it needs a narrower layout, and jobs 232 and 263 show what a new layout costs.
- **Names cut in the middle of a word** on the chain picture: t02 R38 (last letter alone on a line), t03 R16, t06 R9, t08 R3. `overview._wrap` measures all letters as equally wide. A few lines, 4 of 12, minor.
- **Broken letters** in t04 (R1, R2, R4, R7): already H11.
- **The species is on neither picture.** It is in the text of the page only. One word in the title line, 12 of 12, about 1 line. A journal would ask for it in the caption.
- **Two themes.** The chain picture is always light, the map follows the reader's system, so in dark mode the page shows one white and one black picture.
- "[ABSTRACT ONLY, needs PDF ...]" is a work note and stands in the title of t01, t07 and t10. A reader of the figure cannot use it.
- "unknown" is printed in the enzyme colour in t06 (R10, R11), while other steps say "enzyme not named".

## Limits

I was the only reader, and I knew which picture was new. No blind reading was done. I viewed 7 of the 12 marked maps and 2 of the 12 marked chain pictures (t02, t07); the rest rests on counts. The trial tags and arrowheads are rough. I did not judge whether any route is right.
Web pages were read as search summaries only (Nature figure guide, SBGN process description, two "ten simple rules" papers), not in full.
