"""gen_style.py <payload.json>: what style does the served drawing (generate svg) and the SBML geometry take; ring candidates' numbers on the kept payload."""
import json
import os
import re
import sys
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-61/src")
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision import diagram as D  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.diagram import render as R  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

fm = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OPTS = {"strict_db": True, "export_mode": "pathwhiz"}
big = build_big_payload(fm)
svg = G.generate(big, DEFAULT, "svg", export=OPTS).decode("utf-8")
print("served data-style:", re.search(r'data-style="(\w+)"', svg).group(1))
kept = G._kept(view(big, DEFAULT), OPTS)
dm, rep = G._dm(kept, OPTS)
m = R.build(dm)
print("loops:", [[str(j.label) for j in L["steps"]] for L in R.find_loops(m)], "ring_pick:", R.ring_pick(m)[1] or "ok")
rows = list(D.candidates(dm))
for r in rows:
    print("cand", r[0], r[1], r[2], "score", round(r[7], 1), "cross", r[6]["crossings"], "back", r[6]["backward_products"])
print("geometry style:", D.drawing_geometry(dm)["style"])
