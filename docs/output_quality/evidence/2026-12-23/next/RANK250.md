# Job 250: the twelve ideas, ranked

One Opus reader. All readings and labels are AI-made. Nothing in the repo was changed, no model call, KEGG from cache only.
I looked at all 12 drawings except the full map of s06, and all 5 overviews, before I read any idea (`notes_before.md`).
Counts: `count.py`, `pool.py`, `elig.py`, `ends2.py`. Trial pictures: `ov/` (chain pictures), `sim/` (maps drawn again).

## Answer

| Rank | Idea (from) | Claimed, of 12 | Checked, of 12 | Seen in a trial picture | Risk of a wrong picture | Lines |
|---|---|---|---|---|---|---|
| 1 | Chain picture for every pathway, every confirmed step (a1), with a real molecule at each end (b1) | 12, and 6 | **11** (6 clear, 5 in part; s03 reads well already) | s01 s07 s08 s10 s11 s12 | low: no layout, map untouched | about 35 |
| 2 | One enzyme box per step, "+N more" (a3, d1) | 6, and 8 | **6** (s04 s06 s07 s09 s10 s12), s11 slightly | s07 s09 s12 | low | about 25 |
| 3 | By-products and carriers small at their step (a2, d2) | 6, and 5 to 8 | **4 strong** (s04 s05 s06 s09), **4 slight** (s01 s02 s11 s12) | s05 strong, s01 slight, s12 mixed | middle: a real link can go small | about 45 |
| 4 | Show that two boxes are the same molecule (c1, form B) | 10 | **5** (s07 s08 s10 s11 s12) | none drawn | low as a caption, middle as lines | about 25 |
| 5 | A membrane or part shares its organelle's band (d3) | 4 | **4** (s04 s08 s10 s11) | none drawn | middle: the membrane must stay named | about 15 |
| 6 | A step drawn both ways when the record says so (b3) | 3 | 3, not checked by me | - | middle: also changes SBML and the route | about 10 |
| 7 | One reaction cited from KEGG and from Rhea is one step (b2) | 2 or 3 | 2, not checked by me | - | middle: joins steps | about 25 |
| 8 | Big maps keep a dashed step that bridges (c3) | 5 | 0 today | - | middle: unlabelled steps | about 3 for the route half |
| out | One molecule, two boxes, joined by name (c2) | 3 | - | - | closed | - |

By the count alone idea 3 (8) comes before idea 2 (6). I put 2 first because its six are plain to see, it cannot hide a link, and
idea 3 changes the same file after it. Swap them if you want the strict order.

**Do idea 1 first.** It already solves, in one picture, what ideas 2, 3, 4 and 5 try to mend on the map: one enzyme name with "+N more",
by-products under the arrow, no bands and so no split molecule. It does not lay the map out again, which is what sank job 232.
After it, ask again how much ideas 4 and 5 still add.

## Where the proposers' counts were wrong

- **d1 counts four maps twice.** A map with regulation links holds two views, and the script counted both. Right figures, boxes to
  steps with an enzyme: s02 43 to 39 (not 108), s04 130 to 87 (not 266), s11 31 to 24 (not 65), s12 31 to 19 (not 62). "Up to 16 on one
  step" in s04 is 8. So s02 gains nothing to see and falls out of the list.
- **a1**: 76 of 357 confirmed steps are one-step chains when every confirmed step is covered (21%). The proposer said 73 of 306.
- **a2, a second cause.** In s01 phosphate is big because the title holds the word: `is_subject("pi", "... pyridoxal 5'-phosphate ...")`
  is True. Every title with "phosphate" in a longer name does this. In s02, s11 and s12 the cause is the one a2 read: a side made only
  of currency molecules keeps all of them big, water and phosphate too.
- **d2 misses where the data comes from.** The drawing may read only `pathway.json` (RULES 10) and holds no KEGG map. The map's main pair
  must be stored during the run, so it costs more than the 30 lines said. Without a guard it also cuts real joins: s04
  (diacylglycerol, CDP-ethanolamine), s10 (succinate, glutamate), s11 (PRPP), and in w02, w05 and g_20. On the told route it cut 0.
- **c1**: 10 of 12 hold split molecules, right. But s04 has 25 and s06 33 with a copy in "location not stated". That many more lines help
  nobody on those maps, and s02, s05 and s09 have no bands at all. A reader sees a gain in 5.
- **b1**: the picture gains in s02 (last box Orthophosphate) and, in the new chain picture, in s01 (last box hydrogen peroxide).

## 1. A chain picture for every pathway, with every confirmed step

**New reason against rows 82 and 84 (jobs 225, 227).** Job 227 passed 10 of 10 readers, but only above 25 confirmed steps. That limit came from
pictures of big maps. Smaller maps were left out by design and never tested. Of 128 other saved rows only 5 get the picture today and 83
rows with 3 or more confirmed steps get none.

**Change.** `out/overview.py`:
- drop the limit of 25; draw for every pathway with at least 2 confirmed steps;
- after the main route, cover the confirmed steps not yet drawn with further chains, longest first, each step once;
- pack one-step chains several to a row, with a clear space between them;
- head them "Other confirmed steps: X to Y", never "Route n of m". In s11 a step written AMP to PRPP leads the whole purine chain, and
  "Route 2: AMP to IMP" reads as a claim nobody made. The caption and title must say what is shown;
- an end box, and the first and last molecule in the text, never holds a molecule with no carbon while one with carbon stands on that side. No
  "most carbon wins" rule: its proposer saw it choose glutamate over pyruvate.
Files: `overview.py` (274 lines after 247), `describe.py` for the ends in the text (394 lines after 247, so about 3 lines at most),
`tests/unit/test_j227.py`. **Start only after 247 is settled: same files.**

**Test, free, seconds.** 12 rows drawn with seed 250 from the 74 in list A below, plus 3 big ones (w05, p03, pb36_6).
| Mark | Pass | No |
|---|---|---|
| Every confirmed step once, every input and output named | 15 of 15 | any miss |
| `pathway.json`, `pathway.sbml`, `pathway.svg` | 0 changed bytes | any |
| Blind fresh reader, two questions a row with a key written by code from the file ("what does X become", "what comes after step N"), 24 in all | at least 21 right from the chain picture, and more than from the full map | under 18 right, or not more than from the map |
| Same reader, chain picture against full map, order mixed | easier in at least 9 of 12, worse in at most 1 | worse in 3 or more |
| End boxes without carbon beside a molecule with carbon | 0 | any |
| Time, and height of the 3 big ones | under 1 s a row, at most 10,000 px | over |
Anything between pass and no is "not decided". s06 comes out at 13,535 px without packing, 43 further chains, 24 of one step.

## 2. One enzyme box per step

**Change.** Drawing only. The enzymes of a step become one box: the first named one and "+N more", all names in the hover text, a name before a bare
number (the overview's `_enzyme` rule, reuse it). A complex is one entity in the file and stays one. Keep the dashed, no-id and "added" marks:
the box wears a mark only when every enzyme in it does, and the hover says which. A small new file called from `out/drawing.py` (376 lines).
SBML and `pathway.json` stay. Can run beside idea 1: no shared file.

Trial, scratch only: canvas area s07 -36%, s09 -42%, s12 -28%, s10 -7%. Time s07 25 to 8 s, s09 113 to 74 s, the others the same.
Closest rows: 65 and A117 change what a box says, not how many there are. Not closed.

**Test, free.** 10 rows with seed 251 from the 23 in list B (at most 30 steps drawn, so well under a minute each). No big map is needed.
| Mark | Pass | No |
|---|---|---|
| Enzyme boxes on the map | equal to the steps that have an enzyme | more |
| Enzyme names lost from the hover text | 0 | any |
| `pathway.json` and SBML | 0 changed bytes | any |
| Canvas area falls by 15% or more | at least 6 of 10, and grows by over 5% in at most 1 | under 4 |
| Blind reader, X and Y mixed | new easier in at least 7 of 10, old in at most 1 | new under 5, or old in 3 or more |

## 3. By-products and carriers small at their step

**Change, in two parts, measured apart.**
- Part 1, about 8 lines, no new data. Water, H+, phosphate and diphosphate are never big while a molecule with carbon stands on that side, and are never
  "the subject" because of a word inside a longer name. `vendor/currency.py` `is_subject`, `vendor/diagram/render.py` `all_side`. It mends s01, s02, s11, s12.
- Part 2, about 35 lines. A molecule that KEGG's map does not draw for the step's reaction goes small. The orient step stores that at run time
  (`build/orient.py`; `run.py` is at 400 lines, so no new call there), `out/drawing.py` passes it on, `render.py` `cur()` reads it.
  Stays big: what one confirmed step makes and another uses (`out/route._links`), the title's molecule, and the last big one on a side.
Links that would go small before the guard: s06 99, s04 45, s05 30, s09 15, s02 11, s11 8, s10 6, s01 5, s07 5.

Trial: s05 is much better, the main chain is one straight row and the page-wide wires are gone. s01 slightly better. s12 is **mixed**: water no
longer sits in the chain, but the map wrapped into two plastid panels. So this one needs the reader. No row or error closed it.
Touches `drawing.py` and `render.py`: **after idea 2**, before 4 and 5.

**Test, free, cache only.** Part 1: every saved row where it acts (first count them; 4 of these 12, 3 of 40 others). Part 2: 10 rows with
seed 252 from the 16 in list C.
| Mark | Pass | No |
|---|---|---|
| Joins between two confirmed steps lost on the map | 0 | any |
| Molecules of the told route drawn small | 0 | any |
| All molecules made small, read against their record | at most 1 in 20 is a real intermediate of this pathway | more |
| Blind reader, X and Y mixed, part 2 | new easier in at least 7 of 10, old in at most 1 | new under 5, or old in 3 or more |
| Rows without a cached KEGG map | listed as not tested | counted as passed |

## 4. The same molecule in two places says so

**Change.** `vendor/diagram/render.py`: under each copy a small caption, "also at R11", for a molecule that confirmed steps share across bands. I would try this
before the dotted line: it adds no wire, needs no new layout and still works on a big map. The dotted line is the second form, for maps with few copies.
Neither moves a step or suggests a place, so neither needs a ruling. The job 232 readers named this trouble themselves: they had to match names across bands.
**After idea 3** (same file), and only if readers still need the map once idea 1 is in.

**Test, free.** 10 rows with seed 253 from the 44 in list D, 2 split molecules each, question "which step uses this molecule next".
Pass: at least 17 of 20 right with the caption and at least 5 more than without, old easier in at most 1, 0 false captions, canvas within 5%.
No: under 3 more right, or old easier in 3 or more.

## 5. A part shares the band of its organelle

**Change.** `out/drawing.py`: the bands use `PART_OF` from `out/sbml.py`, as the SBML has since job 209 (row 60). Each moved step carries its own place in words
("inner membrane"). No place is added or guessed. The table is short and general. Rare: 16 of 128 other rows, so its reach is the smallest of the five.
Transports between the part and the whole must stay drawn. **After ideas 2 and 3** (same file).

**Test, free.** 10 rows with seed 254 from the 16 in list E. Pass: fewer bands in 10 of 10, every moved step names its own place, 0 transports lost, new easier in
at least 6 of 10 and old in at most 1. No: any place or transport lost, or old easier in 3 or more.

## Order

247 settled, then **1**. **2** can start now beside it. Then **3**, then **4**, then **5** (2, 3 and 5 share `drawing.py`; 3 and 4 share `render.py`).
Each is measured against slim/loop at its start, one change at a time. The best three to build: 1, 2, 3.

## Lower, or dropped

- **6, both ways (b3).** Not closed: job 200 turned steps, this turns none. But it is a step change, not a drawing change: SBML and route read the flag, and the same
  kind of cached record was wrong in 19 of 32 cases there. Test only with a second record per step, by its own marks.
- **7, KEGG and Rhea twins (b2).** Not closed: 187, 219 and 228 never compared across the two databases. Few boxes go, no gap closes.
- **8, bridging dashed steps (c3).** The general half is unlabelled and adds clutter. The half for steps on the told route is right in one case: once 247 is in, the chain picture
  can tell a dashed step the big map leaves out. Add it to 247's follow-up if a count finds such rows. None of the 12 has one today.
- **Dropped: joining by name (c2).** Rows 67, 85 and 86 closed it, and the new reason is one row (s12). Its own count says pieces fall in 1 of 132 rows.
- **c1 form A**, drawing an unplaced step in its neighbour's band: not ranked. See below.

## Seen while checking, nobody's idea

Mine, so someone else should judge it. The pill "1x" stands on nearly every line in 11 of 12 maps (7 to 44 on one map) and often covers it. The overview already
leaves a 1 out. One condition in `render.py` `decorate`, and `selfcheck.py` expects the pill, so that check changes too.

## Not checked

The full s06 map by eye. Ideas 6 and 7 beyond their proposer's text. Ideas 4 and 5 were not drawn. My trials of idea 3 were rough (by name, no guard), so
s11 could not be judged from them. s11 and s12 are older runs with no stored main route. No blind reader has seen any of these pictures: the gains are my reading.

## Only Angad can decide

Whether an unplaced step may be drawn in its neighbour's band with its "place: not stated" label (c1 form A). It is against "no place is guessed" as it stands.

## Rows free for the tests (open rows, none of the 12, no hold row)

Numbers are lines of `C:/t/slimfetch/j247/list.txt`; g_ rows are in `C:/t/slimfetch/plant/p3/runs`. Counts only were read, no picture.
- A, 74 rows, no overview today, 4 or more confirmed steps: 01 03 04 05 06 07 10 11 12 13 15 18 19 20 22 23 24 25 26 27 29; g_1 2 3 4 5 6 7 9 10 11 12 14 15 16 17 20 22 23 24 25 27 29 36 38 39 40 43 44 46 50 51 54 57 58 60 62 67 68 70 75 76 77 78 80 81 84 85 86 88 89 94 96 98
- B, 23 rows, boxes fall by 25% or more: 01 04 19 20 29; g_2 3 9 10 12 20 21 22 25 27 43 54 58 66 80 84 87 88
- C, 16 rows, 5 or more links go small: 05 06 10 12 15 23 27; g_2 21 43 57 68 76 81 94 98
- D, 44 rows, 2 or more molecules split by place: 01 03 04 06 11 13 15 19 20 22 23 24 27 29; g_2 3 6 9 10 15 16 20 21 22 23 25 39 40 43 51 58 60 63 65 68 70 76 77 78 80 81 84 88 96
- E, 16 rows, a part beside its organelle: 06 07 08 23 30; g_2 5 10 17 22 65 68 70 81 94 96
B, C and D hold only rows with at most 30 steps drawn. Some names stand in two lists: use a fresh reader for each idea.
