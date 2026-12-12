"""Does the stub-stub fix change any kit drawing? Render each kit pathway with the old and with the new unoverlap and compare the svg hash and crossings."""
import sys, json, hashlib, subprocess, re
tree = sys.argv[1]
sys.path.insert(0, tree + "/src")
from t2pw.vision import diagram, generate as G
from t2pw.vision.diagram import render as R
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import view, DEFAULT
old_src = subprocess.run(["git", "-C", tree, "show", "bda0c5fe:src/t2pw/vision/diagram/render.py"], capture_output=True, text=True, encoding="utf-8").stdout.replace("\r", "")
m = re.search(r"^def unoverlap\(nodes\):.*?(?=^def pill_at)", old_src, re.S | re.M)
ns = dict(R.__dict__); exec(m.group(0), ns); old = ns["unoverlap"]; new = R.unoverlap
for slug in sys.argv[2:]:
    fm = json.load(open(f"C:/t/vis-runs/out/oq/OQ50m3/{slug}/final_payload.json", encoding="utf-8"))
    kept = G._kept(view(build_big_payload(fm), DEFAULT), {})
    out = []
    for name, fn in (("old", old), ("new", new)):
        R.unoverlap = fn
        dm, rep = G._dm(kept, {})
        row = []
        for st in ("bands", "cell", "spine"):
            chosen, svg, mm, lay = diagram._draw(dm, st)
            row.append((st, hashlib.sha256(svg.encode()).hexdigest()[:8]))
        out.append(row)
    print(slug, "same" if out[0] == out[1] else "DIFFERENT", out[0], out[1])
