"""Vendored code, copied from src/t2pw/vision at 7d6d9dce. Import lines changed, plus the edits listed below.
Edits inside slim are allowed, each noted here (slim/RULES.md):
- diagram/render.py, after the transport loop in build(): the lines of a possible transport get e.poss, so they are drawn dashed
  like a possible step's (job 57).
- diagram/render.py, legend_plan and legend_svg: the "possible step" and "inferred" transport lines say what is true for slim's dashed
  steps (unclear, unconfirmed or database only), and the "N exported, N withheld" count is gone: not every link is in the SBML (job 83).
- diagram/render.py, a step's hover text says who gave its place (the record's place_from), else "from the pathway" (job 94).
- diagram/render.py, Router and hops_svg: same routes and same SVG, faster: the search numbers grid cells instead of using tuples and
  dicts, and arrowhead distances are measured only where two lines cross (job 97).
- diagram/: render returns the first view; the toggle's view is routed (model.whole) only for a candidate that would win on the rest of
  its score, and for the ring gate, because the score counts the texts of both views (job 97).
- diagram/render.py and selfcheck.py, the legend line of a marked transport also covers one no database confirms (job 126).
- diagram/render.py, the place badge of a step with no place names the places recorded for its enzymes (all in the hover text), with a
  legend line (slim job 190); the names run over lines, wider before taller (slim jobs loc2, loc4).
- diagram/render.py, build() and main_row: the marked row of the spine style is the given main route (the model input's "main_route")
  when the row can hold all of it, else the longest chain, labelled so (slim job 215).
- currency.py is_subject and diagram/render.py build(): water, H+, phosphate and diphosphate are a title's subject only as a word of
  their own, and are never a big molecule while one with carbon stands on that side (slim job 253).
- diagram/render.py, legend_plan: a line explaining "+N more" when a step's enzymes are one box (slim jobs 251, 254), and one saying a regulation line to such a box may act
  on one of its enzymes only; diagram/selfcheck.py fails when an enzyme of such a box is nowhere in it (slim job 256).
- diagram/render.py place_view and the new diagram/stubs.py: a side label under or over another box is moved last to the nearest free
  spot inside its place box (slim job 259, ERRORS.md H9). diagram/__init__.py _draw does that only to the drawing it chose.
- diagram/render.py also_at: a molecule drawn in two places says "also at R5" inside its box, with one legend line; only on the drawing
  diagram/__init__.py _draw chose (slim job 257).
- diagram/render.py, legend_plan: where the drawing has a molecule drawn again only at dashed steps, the "also at" entry says that
  some repeats lack it; diagram/__init__.py _draw keeps the first drawing when the second one raises and marks the svg tag (data-kept),
  which out/drawing.py turns into a problem line (slim job 262).
- diagram/render.py build(): a step's left or right participant may carry its own "biological_state_key"; the drawn node sits in that
  place, else in the step's (slim job 433, so the drawing has the places the SBML writes).
"""
