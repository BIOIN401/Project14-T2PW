# Job 97 review: APPROVE WITH CONDITIONS (condition 1 must land before the merge)
The router gives the same routes as the old one. The lazy toggle view does not: it can change which drawing is chosen.

## Findings
1. **HIGH, blocks the merge.** vendor/diagram/__init__.py:94-102. The claim that the score reads only the toggle's node overlaps is
   wrong. layout_metrics.py:623 counts `jargon_text` over the whole SVG, both views, 1 point per text ("place: not stated"). The new
   code scores without the toggle, and the lost points differ by style (fresh24/223: 8 in bands and cell, 34 in spine).
   Proof, real base and new code on cut-down saved pathways in j97rev/parts_2: part30.json (3 steps of s_ketone) goes from cell to
   bands, part31.json (2 steps of s_catecholamine) from bands to spine. Rate: 0 of 57 whole saved files, 2 of 266 random parts.
   Smallest fix, 4 lines before line 101. The missing words can only raise a score, so only a would-be winner needs its toggle:
       if m.full is not None and (best is None or row[7] < best[7]):  # jargon_text counts the texts of both views
           svg = m.whole()
           q = svg_layout_metrics(svg)
           row = (s, order, t, svg, m, lay, q, _score(q, m, lay, other))
   Tested on a scratch copy: both cases, 17 saved rows and pb36/5 byte-identical to base; pb36/5 95 s (coder: 91 without it).
2. **LOW.** RESULT.md, ERRORS A78 and vendor/__init__.py:10 say the toggle is routed only for the kept drawing. Correct with the fix.
3. **LOW.** render.py:3505 `checks()` has no caller left. Delete it (about 16 lines), keep `node_overlaps`.
4. **LOW.** `lazy`, `_whole` and its `hasattr` can go (about 8 lines): `render` always returns the first view and sets `m.whole`; the
   ring rows call `m.whole()`. Keep `@cache`: `draw_view` must not run twice on one model.

## The five questions
1. Router: same for every input its callers can give, by reading (heap order, costs, limit, off-grid starts, empty owner sets, marks).
   17 saved rows the coder did not use, 14 with transports or a toggle: svg, html and problems identical. Ring: s_ketone draws one
   with style="ring"; svg, metrics and geometry equal base. None of 483 saved drawings picked a ring by itself.
2. Yes, the choice could depend on the toggle: finding 1. No warning does. The ring gate's selfcheck still gets both views.
3. No leak. The only cache lives in one render call. The first row drawn again after 16 others is identical.
4. Not all lines are needed: findings 3 and 4.
5. The code merges cleanly with 4862ce29. slim/ERRORS.md conflicts (A77, A78): keep both rows. Unit tests on the merged code: 473
   passed, 0 survivors, and the same with the fix.

## Numbers
Lines: t2pw_slim/ +111 -74, tests/ +29 -0, as claimed. Time for the 17 rows, one pass each: base 344 s, new 156 s, with the fix 186 s.
No steps change, so found, extra and wrong do not apply. No model call, no hold row, 0 survivors in every run.
Not covered: 19 large toggle files ran out of time in the score comparison. Nothing for the product owner to decide.
