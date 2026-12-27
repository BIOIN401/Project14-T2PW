# Job 232: result

## Repair round

Final code 80f3ef0a (docs 57175204), slim/fetch-j232, not pushed. Marks 1 and 2 are met, the time limit too. Mark 3 is the new reading.

**Changed.**
- Rule: the code's link test (_Text.link) for what joins, and its identity tests (same KEGG id, lookup/compounds.same_molecule) for one
  molecule under two names. No new list. Read over every shown step, then only drawn steps are moved.
- Block: proteins named (they were internal ids), enzyme names cleaned, another pathway's step and its own boxes faded with the words
  "part of another pathway", and the sentence under the heading now says a side molecule or carrier may be shared.
- Review's cuts: under() is gone, _post in drawing.py puts the block in the views it already splits (part= argument). The hover text cut was
  not made: the renderer adds place and both-ways words only at layout time, so it would save 3 or 4 lines.

**Count** (214 saved rows, hold rows out): 236 steps in 71 rows, 3 or more in 35 (before: 286, 76, 44).
- 3 steps newly stand apart (dev24_101 r4, r5; fresh24_217 r2): all they shared with a confirmed step is a carrier (electron-transfer
  flavoprotein, cytochrome c, H+), which the link test does not count. The block's sentence covers it.
- 10 steps in 7 rows stay in the main drawing only through a dashed step the drawing leaves out (review finding 2's consequence), so they look
  loose there: g_17 r10, g_85 r11 and t3, pb36_12 r5, pb36_21 r1, set32_s_glutathione r13, set32_s_omega3 r6, r9, r10, w04 t3.

**Mark 1** (71 rows, verify.py and hover.py, old and new replayed again, one process at a time): 236 block steps and 615 inputs and outputs, the
same step numbers as before each once, block equal to the rule walked again in verify.py, 0 changed bytes in pathway.json, pathway.sbml,
overview.svg and description.md, no old hover text or flag lost, no protein named by id, no molecule of a block step printed like one a
confirmed step links by, 78 faded block steps with the words. Time: no row over 2 s (worst +0.98 s), all rows 795 s before, 609 s after.
dev24_122 alone loses the regulation toggle.

**Mark 2:** 40 rows with nothing apart, seed 232: 0 changed bytes in all files.

**Failure** (scratch copy, g_17): grouping, block or _post failing gives the old drawing byte for byte, all 39 steps, with a warning.

**Lines** against slim/loop: t2pw_slim +248 -31 (apart.py 180, drawing.py +55 -26, overview.py +13 -5), tests +98, docs +2 -1.
drawing.py is at 400 of 400 lines: the next change there has to remove some first.
**Unit tests:** 703 passed, 0 surviving processes.

**The 12 rows of reading 2** (pictures2.py, seed 233 from 26 rows with 3 or more, 18 seen rows left out; png2/, from 80f3ef0a, light theme, not
looked at, all pairs differ): fresh24_204, fresh24_213, fresh24_222, g_1, g_11, g_30, g_74, g_81, g_86, pb36_17, pb36_21, pb36_27.
pb36_17 is 9,800 px tall, so at 1900 px it is scaled to 0.2 and its print will be very small in both pictures.

**Not checked:** the 12 pairs; hold rows; no live run; pathway.html in a browser; the older review browser checks (view toggle, zoom, hover) were
not repeated. The faded style was seen on one screenshot (dev24_105, not in either reading): it works; its own words are faded with it and pale.

---

# First round (superseded where it differs)

## Answer first

Built and committed (382f160c, 4563d05f docs, 437cc1fc; final code 437cc1fc). Mark 2 is met. Mark 1 is met except its time limit on one row
(g_4, +6.6 s, best of 3). Mark 3 is not judged, and as fixed it is at risk: 3 of the 12 seeded pairs are byte for byte the same picture.

## The fault

apart.py (brief): 377 dashed steps in 85 rows reach no solid step. Under the built rule, on drawn steps only: 286 steps in 76 of 214 rows,
3 or more in 44. Per the review: 377 counts 143 steps the drawing leaves out, does not count 46 transports, and reads 6 joins through left-out steps differently.
Cause: out/drawing.draw lays every drawn step out in one diagram. Nothing separated them.

## What was built

- out/apart.py (new): the rule, the block, and its placing under each view of pathway.svg.
- Rule: checks/off_route.main_compounds (the test build/scope.py uses) with every compound as goal, so only side and currency molecules are
  left out (no hub or carrier list). Same KEGG id joins. A transport joins by cargo. Only drawn steps count. No solid step: nothing moves.
- out/overview._row gained one optional argument (hover text, extra lines, key). overview.svg is unchanged.
- out/drawing.draw: main drawing without those steps, block under it. The renderer's size rules (style choice) are read from all steps, as before.
- If grouping or the block fails, everything is drawn as before (scratch copy: svg bytes equal to old, 39 of 39 steps, both failures).

## Mark 1 (76 rows, replay from pathway.json, no model; verify.py, hover.py, best.py)

- Step numbers drawn: same set as before, none twice, in every view. Block steps equal the rule recomputed in verify.py. 286 block steps,
  752 inputs and outputs, all present. verify.py bad: 0.
- pathway.json, pathway.sbml, overview.svg, description.md: 0 changed bytes.
- Old hover parts of the block's steps missing from the block: 0. Step and molecule flags carried: checked 1546, none missing.
- Time: first pass 17 rows over 2 s; those timed 3 times, old and new in turn: 16 within 2 s (pb36_17 is 15.7 s faster), g_4 +6.6 s
  (36.8 to 43.4). cand.py: the renderer's third wrap of the smaller step set takes 21.5 s against 10.9 s. Fixing it means editing vendor/.
  The other 59 rows were within 2 s on one timing.

## Mark 2

40 rows with nothing apart, seed 232: 0 changed bytes in all six files.

## Mark 3 (not judged; pictures in png/, not looked at)

pictures.py, seed 232 from apart.py's 49 (52 minus the three named), light theme, long side 1900 px:
fresh24_205, fresh24_207, fresh24_214, fresh24_223, g_28, g_43, g_82, g_96, set32_s_cysteine, set32_s_heme, set32_s_shikimate, set32_s_thiamine.

- set32_s_cysteine, set32_s_heme, set32_s_shikimate: old and new are identical. Their apart steps are dashed steps that are not drawn (over 40 steps).
  So only 9 pairs differ and "new in at least 9 of 12" needs all 9. I kept the fixed draw and did not swap rows.
- Little stands apart in g_43 (1 step) and fresh24_205 (2).

## What the drawing carries, in the block

- No-id mark: "(!)" after the name, not the grey disc.
- Added from Rhea and regulation: lines above the arrow. Flags, database record, place source, both-ways note: hover.
- Not carried: hover highlighting of connected lines; the "x n in data" merge of identical steps (each is drawn).
- dev24_122 and g_85 lose the "show regulation" toggle: every hidden link belonged to a block step; the block lists it as a line.
- In a dark theme the block stays light, like overview.svg.

## Lines

t2pw_slim: +256 -28 (apart.py 197, drawing.py +50 -24, overview.py +9 -4). tests: +77 (test_j232.py, 6 tests). Docs: +2 -1.
Unit tests on 437cc1fc: 700 passed, 0 surviving processes. drawing.py is at 397 of 400 lines.

## Not checked

Hold rows. No live run. No solid or known step was scored: pathway.json and SBML are byte identical. The pictures for mark 3. pathway.html was not
opened in a browser (its bytes change only where the svg and the drawing differ). Times were taken on a machine shared with another job.
