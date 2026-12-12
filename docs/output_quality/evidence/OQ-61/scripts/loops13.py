"""loops13.py <tree> <out.json>: for the 9 showcase + 4 study pathways: loops found, ring_pick, every candidate's numbers, the chosen drawing."""
import json
import sys
import time
from pathlib import Path

TREE, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, TREE + "/src")
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision import diagram as D, generate as G
from t2pw.vision.diagram import render as R
from t2pw.vision.drawing_model import from_payload  # noqa: F401
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
from t2pw.clean_model.builder import read_run_meta  # noqa: F401

S = "C:/t/vis-pw12-work/show/d1203/"
PATHS = {k: S + k for k in ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste", "furochromone"]}
PATHS["ent-item6"] = "C:/t/vis-pw12-work/item6/d1203/ent-item6"
STUDY = {}
for line in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text().splitlines():
    s, rd = line.split("\t")
    STUDY[s] = rd
res = {}


def analyse(slug, dm):
    t0 = time.time()
    m = R.build(dm)
    loops = R.find_loops(m)
    plan, why = R.ring_pick(m)
    rows = list(D.candidates(dm))
    ordn = [r for r in rows if r[0] != "ring"]
    rings = [r for r in rows if r[0] == "ring"]
    best = min(ordn, key=lambda r: r[7]) if ordn else None
    chosen = min(rows, key=lambda r: r[7]) if rows else None
    f = lambda r: dict(style=r[0], order=r[1], tiers=r[2], cr=r[6]["crossings"], back=r[6]["backward_products"], score=round(r[7], 2), W=round(r[5]["W"]), H=round(r[5]["H"]))  # noqa: E731
    res[slug] = dict(nodes=len(m.nodes), loops=[len(L["steps"]) for L in loops], loop_steps=[[str(j.label) for j in L["steps"]] for L in loops][:3],
                     plan=bool(plan), why=why, best=f(best) if best else None, rings=[f(r) for r in rings], chosen=f(chosen) if chosen else None,
                     n_candidates=len(rows), secs=round(time.time() - t0, 1))
    print(slug, json.dumps(res[slug]), flush=True)


for slug, d in PATHS.items():
    try:
        analyse(slug, json.loads(Path(d, "pwml_ir.json").read_text(encoding="utf-8")))
    except Exception as e:  # noqa: BLE001
        res[slug] = {"error": repr(e)}
        print(slug, "ERROR", repr(e), flush=True)
for slug, rd in STUDY.items():
    try:
        fm = json.loads(Path("C:/t/vis-runs/out/oq/oq60-khead2", slug, "final_payload.json").read_text(encoding="utf-8"))
        big = build_big_payload(fm)
        export = G.export_options_from_run(rd)
        kept = G._kept(view(big, DEFAULT), export)
        dm, _rep = G._dm(kept, export)
        analyse(slug, dm)
    except Exception as e:  # noqa: BLE001
        res[slug] = {"error": repr(e)}
        print(slug, "ERROR", repr(e), flush=True)
Path(OUT).write_text(json.dumps(res, indent=1), encoding="utf-8")
