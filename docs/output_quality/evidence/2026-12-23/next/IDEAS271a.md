# Job 271 a, the student: what five minutes with pathway.html give

One Opus reader. All readings are AI-made. Repo not changed, no model call, no KEGG call, no other reader's folder opened.
All 24 pictures were looked at before NOW.md, RANK250 or ERRORS.md was read. First look: `FIRST.md`. Counts: `count.py`, `enz.py`, `trial.py`.
Trial maps: `trial/t01`, `t05`, `t06`, `t09` (`m.png`; I looked at t01, t05 and t06). First screen today: `page_t04.png`.
Chemistry remarks below are what looked odd to me on the page. They are not checked against a record: that is reader b's work.

## One line for each: what a reader would most want changed

| Row | Can I say it in five minutes? | Most wanted |
|---|---|---|
| t01 galactose | no | The route starts after galactose, at its phosphate, and is 2 steps. The map's "MAIN CHAIN" row also holds R20, R1 and R18, which are not the route |
| t02 glutathione | yes from the chain, no from the map | The route is not marked on the map. The map marks two other rows, "LONGEST CHAIN" |
| t03 phylloquinol | yes | The map breaks the route over three bands. Show where it goes on |
| t04 cysteine | yes, the short route | R2 and R1 are told again as R75 and R76. The Greek letters are lost (H11) |
| t05 carotenoids | the route yes, the rest no | 911 words stand before the first picture, and the route cannot be found on the map |
| t06 cholesterol | no | The first two route steps have the enzyme "unknown" and seem to run away from cholesterol; the short plain route is filed under "other" |
| t07 glycerol | yes | R7 reads "quinone becomes dihydroxyacetone phosphate" |
| t08 lipopolysaccharide | yes | The names are too long to keep in mind. R4 makes what R5 needs and is drawn last |
| t09 very long chain fatty acids | half | The shortened acid, which is what goes on, is only a "-" line in the chain picture |
| t10 5-aminolevulinic acid | no | The text says no molecule has the name of the product. It is there, as ALA, in the middle of the row |
| t11 melibiose | half | The product has no box, and the row runs on to sucrose |
| t12 allantoin | yes from the chain | The text says no confirmed step makes allantoin, right after "ends in S-allantoin" |

Overall: the glance, the first paragraph and the chain picture do the job in 7 of 12 (t02, t03, t04, t05, t07, t08, t12).
The page hides the chain picture, the map does not show the route, and the three parts call one enzyme by different names.

## Idea 1. The chain picture comes right after the main route; the long lists go under the map

1. **Fault.** `pathway.html` puts the whole description above the first picture: 161 to 911 words, median about 275 (t05 911, t02 746, t01 527,
   t04 504 words of description.md). In t04 at 1366 x 768 the first screen is only text, down to "Where it stops" and its step numbers
   (`page_t04.png`). The part "Branches and separate pieces" tells in prose the steps the chain picture draws right below. Seen in 12 of 12.
2. **Change.** `write_description`: cut the text at "### Branches". Glance and "Follow it" stay on top, then the chain picture, then the map, then
   branches, "Where it stops", "Steps with several enzymes" and "Details" under the map. Same words, nothing folded or dropped; `description.md`
   stays as it is. `out/describe.py`, about 6 lines (387 now, so it must stay under 400).
3. **Reach.** 12 of 12. Words before the first picture fall from 161 to 911 down to 63 to 206 (`trial.py`). Strong in t01 t02 t04 t05, clear in
   t03 t08 t09 t12, slight in t06 t07 t10 t11. **Can break:** a reader who never scrolls past a big map misses "Where it stops", so one line under the
   route should say that more follows below. A file with no chain picture (under 2 confirmed steps) must keep a good order.
4. **Test, free.** 12 unused rows of list A in RANK250. Counted: every sentence of `description.md` once on the page, 0 changed bytes in the other
   files, words before the picture at most 210. Read: screenshots of the first 1366 x 768 screen, old and new mixed, one fresh blind reader, "from
   which molecule to which, and through what?" and "which page is easier?". **No:** any sentence lost, or new easier in under 8 of 12, or old easier in 2 or more.
5. **Closest.** Row 47 (195) put the text on top when there was no chain picture for most rows; rows 111, 114 and 117 (252, 255, 258) then added the
   picture below that text. Nobody has asked about the order since. Row 47 itself notes "large maps are long after the main route".

## Idea 2. The map shows which steps are the main route, in colour, with no box moved

1. **Fault.** Text and chain picture name a main route; the map does not show it. t03 t04 t05 t06 t07 t08 t09 t12: no mark at all.
   t01: the row called "MAIN CHAIN" holds R20, R1, R2, R12 and R18, but the route is R2, R12. t02: two rows are banded as "LONGEST CHAIN"
   (R1, R26, R7, R37 and others; R11, R41, R9, R10, R28, R8), and the route is R10, R11, R1, R3. To find a route a reader must hunt for step numbers: 12 in t05, over two bands.
2. **Change.** After the map is laid out and drawn, colour the step pill and the two arrows (in and out) of each route step. Every pill and arrow already
   carries its step and molecule (`data-k`, `data-p`, `data-ek`, `data-e`), so it is one style rule per step, the molecules taken from
   `overview.chains`. One sentence on the page above the map says what the colour means. Where the row's name would claim more than the route
   (t01, t02), the coloured line replaces it. `out/drawing.py` or a small new file, about 25 lines (`drawing.py` has 380 now, so a new file).
3. **Reach.** 10 of 12. t10 and t11 are older saved runs with no stored route; a new run stores one. Trial: 56 of 56 route steps and 112 of 112 links
   were found by these marks in the 10 rows. In t05 and t06 the route can be followed at once, also where it jumps from one band to another.
   **Can break:** (a) a wrong route becomes louder (t06); (b) with a thicker line the arrowheads grow and cover text, and my rough rule also coloured
   the "place" captions: colour only the pill and keep the arrowhead size; (c) the colour must differ from molecule, activation and inhibition, in light
   and dark, and not be the only sign (thicker line as well); (d) `pathway.svg` opened alone lacks the sentence, so its title should hold it. No legend line:
   that is what sank job 270.
4. **Test, free.** 12 unused rows, at least 6 with bands, routes of 3 steps or more. Counted: 0 boxes, lines or labels moved, 0 bytes changed in SBML and
   `pathway.json`, every route step marked, no other step marked. Read, map only, chain picture not shown, a fresh reader for each side: "list the
   steps of the main route in order". **No:** any move or false mark, or fewer than 10 of 12 routes listed right with the colour, or fewer
   than 4 more than without it.
5. **Closest.** A209 / row 66 (215) marks the route by a row, and only when one row can hold it; A209 says itself that the band style marks no route.
   Row 90 (232) and 263 to 270 failed because the drawing moved. This moves nothing. It is not 247, 266 or 268: no dashed step joins the route.

## Idea 3. One enzyme name for a step, the same in the text, the chain picture and the map

1. **Fault.** The text takes the shortest gene or name, the two pictures take the first full name. 67 of 180 confirmed steps differ, in 10 of 12 rows
   (all but t08 and t11; on the told route or chain itself in 9, not t07). Examples: t04 R2 "CBS" in the text, "cystathionine ?-synthase" in the pictures;
   t12 differs in 5 of 5 steps; t05 in 31 of 49, where the text gives locus numbers (AT5G17230) and the pictures the name. In 9 steps the text and the picture name
   **two different entries**: t09 R5 and R6 EHHADH against HSD17B4 dimer, t12 R14 TTL against allantoin synthase, t04 R19, t01 R10 R12 R13 R14, t02 R8.
   A student takes these for two enzymes, or two steps.
2. **Change.** One function picks the enzyme entry of a step, by the rule both pictures share today. The text says that name and then the gene of the
   same entry: "(urate oxidase, UOX, R21)". `out/describe_terms.py` `tag`, and `out/overview.py` `_enzyme` calls the same pick. About 12 lines, about as many
   removed. The EC number behind a looked-up name stays.
3. **Reach.** 10 of 12, clear in t03 t04 t05 t09 t10 t12, slight in t01 t02 t06 t07. It costs little: glance and route grow by at most 16 words
   (t05 172 to 188), t08 and t07 get shorter, and no route is cut into "more steps" (`enz.py`). **Can break:** a long name makes a long sentence; job 214 let a paper's own name lead
   in the text, and that is lost where the pictures lead with another. The route question to the model also uses `tag`
   (`out/route.py` `question`), so its prompt must keep the old words, or every stored answer is asked again.
4. **Test, free.** All saved open rows, by code: steps whose text and picture lead with different entries (no: more than 0), routes newly cut to fit 200 words
   (no: more than 2 in 100), route prompts changed (no: any). Then 10 unused rows, blind reader, one step a row: "what is the enzyme of this step, in the text and on
   the map: one enzyme or two?" **No:** under 9 of 10 right with the change, or not at least 3 more than without.
5. **Closest.** Row 65 (214) chose the text's rule before the chain picture and the one-box rule existed; row 115 (256) lists every enzyme of a step at the
   bottom, only for steps with two or more. Neither compared what the three parts print for the same step. No row in ERRORS.md has it.

## Order
1 first (smallest, 12 of 12, no picture touched), then 2, then 3. 1 and 3 can run beside 2. 1 and 3 touch different functions, but 3 changes the words the test of 1 reads, so not both at once.

## Seen and left out
- **The title's molecule under its other name** (t02 GSH, t10 ALA, t12 S-allantoin). The file holds the title's name as a synonym in t02 and t10, yet the text says of t10
  that no molecule has it. Real, but only 3 of 12, so below the three. The chain picture already keeps quiet there (`overview.named`), the text does not. Small job, text only.
- **The same two boxes drawn again** with another enzyme or carrier: 9 steps in 3 rows (t02 R29 R34 R42 R41 R40; t05 R78 R79 R80; t07 R8). Could stand under one arrow.
- t04 R2 R1 against R75 R76: two names of one molecule, rows 67, 85, 86. t04 lost letters: H11. t09 and t11, box holds the by-product: H8, row 119. No new reason.
