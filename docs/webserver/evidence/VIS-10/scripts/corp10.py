"""corp10.py -- base vs head corpus replays: raw line diff must be only `<hidden>` false->true lines; hidden counts, chord distribution, edge templates."""
import difflib, json, math, re, sys
from pathlib import Path
from lxml import etree

B = Path("C:/t/vis-pw8-work/replay/c10base/pwml")
H = Path("C:/t/vis-pw8-work/replay/c10head/pwml")
L = lambda e: etree.QName(e).localname if isinstance(e.tag, str) else ""


def d(e):
    return {L(k): (k.text or "").strip() for k in e if isinstance(k.tag, str)}


files = sorted(p.name for p in B.glob("*.pwml"))
res = {"files": len(files), "missing_head": [], "other_diff_files": [], "changed_files": {}, "binding_chords": [], "all_long_pathways": [], "non195_hidden_changed": 0}
for n in files:
    if not (H / n).exists():
        res["missing_head"].append(n)
        continue
    a = (B / n).read_text(encoding="utf-8").splitlines()
    b = (H / n).read_text(encoding="utf-8").splitlines()
    bad = len(a) != len(b)
    ch = 0
    if not bad:
        for x, y in zip(a, b):
            if x != y:
                if x.strip() == '<hidden type="boolean">false</hidden>' and y.strip() == '<hidden type="boolean">true</hidden>':
                    ch += 1
                else:
                    bad = True
    if bad:
        res["other_diff_files"].append(n)
    if ch:
        res["changed_files"][n] = ch
    # chords of Binding (tpl 195) interactions in the base, and whether every interaction of the pathway is a hidden Binding
    r = etree.parse(str(B / n), etree.XMLParser(huge_tree=True)).getroot()
    rh = etree.parse(str(H / n), etree.XMLParser(huge_tree=True)).getroot()
    def edges(root):
        return {k["id"]: k for k in (d(e) for e in root.iter() if L(e) == "edge") if k.get("id")}
    eb, eh = edges(r), edges(rh)
    for i, k in eb.items():
        if k.get("hidden") != eh[i].get("hidden") and k.get("visualization-template-id") != "195":
            res["non195_hidden_changed"] += 1
    n_iv = n_hid = 0
    for iv in rh.iter():
        if L(iv) != "interaction-visualization":
            continue
        ids = [x.text.strip() for x in iv.iter() if L(x) == "edge-id" and x.text]
        es = [eb[i] for i in ids if i in eb]
        if not es:
            continue
        n_iv += 1
        if es[0].get("visualization-template-id") == "195":
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", es[-1]["path"])]
            pts = list(zip(nums[0::2], nums[1::2]))
            if len(pts) >= 2:
                res["binding_chords"].append((n, round(math.dist(pts[0], pts[-1]))))
        if all(eh[i].get("hidden") == "true" for i in ids if i in eh):
            n_hid += 1
    if n_iv and n_hid == n_iv:
        res["all_long_pathways"].append((n, n_iv))
ch = sorted(c for _, c in res["binding_chords"])
res["n_binding"] = len(ch)
res["chord_quantiles"] = [ch[int(q * (len(ch) - 1))] for q in (0, .25, .5, .75, .9, 1)] if ch else []
res["over_600"] = sum(1 for c in ch if c > 600)
res["hidden_edges_total"] = sum(res["changed_files"].values())
json.dump(res, open("C:/t/vis-pw10-work/corp10_result.json", "w"), indent=1)
print({k: v for k, v in res.items() if k != "binding_chords"})
print(sorted(ch))
