"""Vendored code, copied from src/t2pw/vision at 7d6d9dce. Import lines changed, plus the edits listed below.
Edits inside slim are allowed, each noted here (slim/RULES.md):
- diagram/render.py, after the transport loop in build(): the lines of a possible transport get e.poss, so they are drawn dashed
  like a possible step's (job 57).
- diagram/render.py, legend_plan and legend_svg: the "possible step" and "inferred" transport lines say what is true for slim's dashed
  steps (unclear, unconfirmed or database only), and the "N exported, N withheld" count is gone: not every link is in the SBML (job 83).
- diagram/render.py, a step's hover text says who gave its place (the record's place_from), else "from the pathway" (job 94).
- diagram/render.py, Router and hops_svg: same routes and same SVG, faster: the search numbers grid cells instead of using tuples and
  dicts, and arrowhead distances are measured only where two lines cross (job 97).
- diagram/: the toggle's view is routed only for the drawing that is kept (render's lazy, model.whole), not for every candidate (job 97)."""
