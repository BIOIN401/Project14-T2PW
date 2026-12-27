# Jobs 251 and 254: one enzyme box per step. Code review of b43e774d (labels are AI-made)

**APPROVE WITH CONDITIONS.** One condition before the merge (F1). One decision for the product owner (F2).
Job 251 stays a no by its own marks (M4, 3 of 10). Job 254 passes its four marks.

## Steps
Gained 0, lost 0. Drawing only. No solid step changes, so there is no step table.
SBML old and new: same bytes in the 13 rows of the job (`cmp`) and in 8 rows of mine. `pathway.json` and the object in memory unchanged.

## F1. Condition. The printed map no longer says which enzyme a regulation line acts on
`out/onebox.py` lines 42, 65 to 78; `vendor/diagram/render.py` line 3730.
Case: s_glutathione. Seven lines (insulin, hydrocortisone, TGF-beta1, Nrf2, PKA, PKC, CMK) act on GCLC in the file.
The old map draws them to a box "GCLC". The new map draws them to "GCL +1 more (1 of 2 without id)".
`GCLC` is in no text of the new SVG, only in hover titles (grep: 0 text hits new, 2 old). On paper the map says they act on GCL and one more.

| Over 152 saved rows (55 in j228/sc/new, 97 in plant/p3) | Count |
|---|---|
| Regulation links | 287 |
| Links that now end at, or start from, a box | 27, in 11 rows |
| On the box of the same step as before | 27 of 27 |
| Links lost | 0 |
| The enzyme meant is the name on the box | 17 |
| The enzyme meant is hidden in "+N more" | 10: s_glutathione 7, g_29 2, s_carnitine 1 |

In none of the 27 does the picture say the line is about one member and not about all.
The hover text of the line does say it ("Nrf2 activates GCLC").
Smallest fix, about 2 lines:
1. Sort an enzyme that a regulation link names to the front of its box. Tried in scratch (`fixtry.py`): the right name leads in 27 of 27, 0 links lost, and
   the drawing model of the other 146 rows is identical to the commit.
2. The legend line adds: "a regulation line to such a box may act on one of them only".

## F2. Not blocking by the rules, but a real loss on paper: the other enzyme names
A PNG or a print shows a count where the old map printed every name. In 152 rows: 729 steps with several enzymes, 2011 names, 1282 of them no longer printed on the map.

| Where a reader can still find them | All enzymes of a step? |
|---|---|
| `pathway.html`, `pathway.svg` in a browser, hover on the box | yes, all, with ids |
| `description.md` (also on top of the html) | **no**. It gives one enzyme name a step (`describe_terms.py` `tag`). By a loose text search it holds 873 of 2011 names, and all names of only 94 of 729 steps |
| `overview.svg` | no, it uses the same "+n more" |
| `pathway.sbml`, `pathway.json` | yes |

`description.md` names no regulation at all. So after this change no printed page lists the enzymes of a step.
Smallest fix: a short list in `description.md`, one line per step with several enzymes. That is another file, so another small job.

## Minor, no saved row shows them
- F3. `onebox.py` line 63: if the first enzyme is not a protein record, `next(...)` raises StopIteration when a link points at the box. `to_drawing_model` is outside the `try` in `draw`, so the run would stop there.
  Shown on a literal input (`words.py`, "nucleic first"). 0 of 152 rows, and `model.check()` already calls such an enzyme an error. The deletion below removes it.
- F4. One molecule that inhibits two members of one box: the renderer puts a "same as I2" tag on each line, which the legend explains as the same molecules listed twice. That is false. Literal input only, 0 of 152 rows.
- F5. Two members of one box that regulate the same step become one line, and only the first is named in its hover text. Literal input only, 0 of 152 rows.

## Checks asked for
1. **Readers of the model.** `draw` is the only caller. Traced: `build` (merge of equal steps uses the same key as `one_box`), hover, no-id mark, "recorded in" badge, regulation toggle, legend, style pick, ring, `apart.under`. Transporters are not grouped.
   An enzyme that is also a substrate, a product or a cargo keeps its own drawing and its links. An enzyme shared by steps in two places: the link stays on the step it was on (27 of 27).
   One name is reported lost (g_7 "unknown"): the renderer retitles it, not a loss. Faded and dashed steps: unchanged.
2. **Regulation.** F1.
3. **selfcheck.** It now compares the picture with the model after grouping. It still tests one box a step, the links, the marks, the overlaps. It no longer tests that every enzyme of `pathway.json` is in the picture.
   Shown: on g_50 I removed every hidden name and wrote a false count, and it still reports 0 failures. In a run it is used only to choose a ring drawing. The unit test is now the only guard on names. Note, not a fault of a run.
4. **My rows** (none named by the coder):

| Row | Why | Old | New | Area | selfcheck failures |
|---|---|---|---|---|---|
| s_omega3 | 5 links, no step with several enzymes | svg 091b49879e04 | same bytes, svg and html | 1.00 | 11, 11 |
| s_kdo | no step with several enzymes | svg 56d0995a171d | same bytes, svg and html | 1.00 | 0, 0 |
| s_glutathione | 9 links, 7 to a box | 3572 x 2912 | 2189 x 3776 | 0.79 | 1, 0 |
| s_carnitine | 1 link to a box | 2805 x 2571 | 2914 x 2399 | 0.97 | 0, 0 |
| p_10 | falls under the renderer's 150 drawings limit | 2937 x 3512 | 2810 x 2212 | 0.60 | 3, 3 |
| g_17 | same | 3446 x 3650 | 3471 x 2618 | 0.72 | 4, 0 |
| p_9 | same | 5676 x 2744 | 5517 x 2344 | 0.83 | 9, 4 |
| g_11 | same | 3265 x 3025 | 3287 x 2295 | 0.76 | 3, 4 |

   Fewer boxes let 10 rows pass that limit, where the renderer tries every style. I feared slow drawing. It is not slower (p_10 11 s to 5 s, g_17 24 to 21, p_9 44 to 38, g_11 29 to 20).
5. **Size.** Package +86 -3 (`onebox.py` +79, `drawing.py` +3 -2, `render.py` +2, `vendor/__init__.py` +2 -1). Tests +50. The brief asked for about 25.
   Can go now: the branch for a complex as first enzyme (0 of 152 rows; a hexagon for a group of enzymes would also mislead), the helper `to` with its `next(...)`, and the second unit test (12 lines).
   Tried with the F1 sort: 73 lines, same models. `_said` repeats most of `render.entity_hover` and could be replaced by it. The rest (links, hover) is needed. 25 was too low.
6. **Rules.** 710 unit tests passed, 0 survivors. Files 79, 377 and 50 lines. No environment read. No new `t2pw` import (three old ones inside a function of `vendor/layout_metrics.py`, not from this job). No name or id added. No mock.

## The blind reading
Count confirmed from READ.md and key.json: new easier 11 (01 02 04 05 06 07 08 09 11 12 13), old 1 (10), same 1 (03). Of the 11: 4 high, 4 medium, 3 low confidence.
All 26 answers agree with the key, 13 a side. Guesses: 2 a side.

What 13 against 13 can show: the new map does not break simple chain reading badly. With 0 wrong in 13, a true error rate up to about 21% is still possible on each side.
What it cannot show:
- That the new map is easier. Both sides are at the ceiling, so the test had no room to show a difference. M3 could only catch harm.
- That nothing is lost. No question asks about an enzyme or a regulation line, the only two things the change touches. The reader said in every pair that the new map hides the names.
- Row 07 asks for the same answer twice, so its second answer could be learned from the first picture.
The preference is the only evidence of a gain. It is one AI reader who could see the "+N more" style. 11 to 1 is unlikely to be chance, but it is an opinion.

## What the reports left out
- That names and regulation targets are gone from a print, and that `description.md` does not hold them.
- That 10 of the links in saved rows now end at a box that shows another name (251 says "9 now end on a box", not that the name is hidden).
- That selfcheck no longer covers enzyme names.
Their other numbers agree with mine: areas (13 of 13), SBML, unit tests, names in the hover text, links.

## Not checked
The ten rows of 251 redrawn. Dark and light print. A live run. A real complex with several members in a box (none saved).

## For the product owner
May a printed map give a count of the enzymes, if `description.md` lists them all? If yes, F2 is the next small job.
