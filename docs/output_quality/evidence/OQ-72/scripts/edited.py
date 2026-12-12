# edited.py <tree> <outdir> : the urea_cycle study payload with the directions of its first steps edited (">" "<" "<>" "<" "<>" ...), drawn in every style
# (incl. the ring), self-check + drawing_vs_sbml on each, SBML re-exported. Offline. Writes <outdir>/<style>.svg and report.txt.
import html, json, os, re, sys
from pathlib import Path
tree, outd = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.stdout.reconfigure(encoding="utf-8")
outd.mkdir(parents=True, exist_ok=True)
RD = "C:/t/vis-runs/new1203-out/legs/urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict"
from t2pw.clean_model.builder import read_run_meta
from t2pw.vision import diagram
from t2pw.vision import generate as G
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
import importlib
SC = importlib.import_module("t2pw.vision.diagram.selfcheck")

fm = json.loads(Path("C:/t/vis-runs/out/oq/oq72-urea_cycle/urea_cycle/final_payload.json").read_text(encoding="utf-8"))
rxs = fm["processes"]["reactions"]
EDIT = {0: "<", 1: "<>", 2: "<", 3: ">", 4: "<>", 5: "<"}
for i, d in EDIT.items():
    rxs[i]["direction"] = d
big = build_big_payload(fm)
export, meta = G.export_options_from_run(RD), read_run_meta(RD)
kw = dict(export=export, meta=meta, offline=True, run_dir=RD)
kept = G._kept(view(big, DEFAULT), export)
dm, rep = G._dm(kept, export)
print("drawn directions:", [r["direction"] for r in dm["processes"]["reactions"]][:8])
sbml = G.generate(big, DEFAULT, "sbml", **kw).decode("utf-8")
(outd / "served_edited.sbml").write_text(sbml, encoding="utf-8")
geometry = diagram.drawing_geometry(dm)
print("sbml per-step (id, reversible, t2pw:direction):")
for m in list(re.finditer(r'<reaction id="(r_\d+)"[^>]*reversible="(\w+)"', sbml))[:8]:
    seg = sbml[m.start():m.start() + 200000]
    seg = seg[:seg.find("</reaction>")]
    d = re.search(r'<t2pw:direction value="([^"]*)"', seg)
    print("  ", m.group(1), m.group(2), d.group(1) if d else None)
f = [x for x in OC.drawing_vs_sbml(dm, kept, geometry, sbml) if x["severity"] == "error" and ("arrowheads" in x["detail"] or "rhea" in x["detail"].lower())]
print("drawing_vs_sbml direction/rhea errors:", len(f), [x["detail"][:140] for x in f[:3]])
for st in (None, "bands", "cell", "spine", "ring"):
    try:
        chosen, svg, m, lay = diagram._draw(dm, st)
    except ValueError as e:
        print(st, "not drawable:", e)
        continue
    css = "<style>" + diagram._css() + "</style>"
    svg = re.sub(r"(<svg [^>]*>)", lambda mm: mm.group(1) + css, svg, count=1)
    name = st or "auto"
    (outd / (name + ".svg")).write_text(svg, encoding="utf-8")
    issues = [x for x in SC.check_svg(dm, svg) if "arrowhead" in x or "direction" in x or "stated" in x]
    print(name, "chosen", chosen, "selfcheck arrowhead/direction issues:", len(issues), issues[:2])
