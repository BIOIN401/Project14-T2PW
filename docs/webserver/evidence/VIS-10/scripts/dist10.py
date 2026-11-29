"""usage: dist10.py OUT.json PWML... -- per interaction viz: edge template, chord (end to end), path length, hidden flags."""
import sys, re, math, json, pathlib
from lxml import etree
L = lambda e: e.tag.rsplit("}", 1)[-1].split(":")[-1] if isinstance(e.tag, str) else ""
def d(e): return {L(k): (k.text or "").strip() for k in e}
res = {}
for p in sys.argv[2:]:
    r = etree.parse(p, etree.XMLParser(recover=True, huge_tree=True)).getroot()
    edges = {}
    for e in r.iter():
        if L(e) == "edge":
            k = d(e)
            if k.get("id") and k.get("path"):
                edges[k["id"]] = k
    rows = []
    for iv in r.iter():
        if L(iv) != "interaction-visualization": continue
        ids = [x.text.strip() for x in iv.iter() if L(x) == "edge-id" and x.text]
        es = [edges[i] for i in ids if i in edges]
        if not es: continue
        vis = [e for e in es if e.get("hidden") != "true"] or es
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", es[-1]["path"])]
        pts = list(zip(nums[0::2], nums[1::2]))
        chord = math.dist(pts[0], pts[-1]) if len(pts) >= 2 else 0
        rows.append({"tpl": es[0].get("visualization-template-id"), "chord": round(chord), "hidden": [e.get("hidden") for e in es]})
    res[pathlib.Path(p).parent.name + "/" + pathlib.Path(p).name if len(sys.argv) > 8 else pathlib.Path(p).stem] = rows
json.dump(res, open(sys.argv[1], "w"))
for k, v in res.items():
    b = [x for x in v if x["tpl"] == "195"]
    o = [x for x in v if x["tpl"] != "195"]
    if v: print(k, "binding", sorted(x["chord"] for x in b), "other", sorted((x["tpl"], x["chord"]) for x in o))
