"""VIS-14 A/B: base vs head PWML. Walks both trees in parallel; every element whose own text or attributes differ is recorded
as parent/tag. Allowed: protein/gene-name and protein-location/label-type (subunit -> gene). Anything else, or differing
element counts / structure, is unexplained. usage: abdiff14.py OUT.json BASE_DIR HEAD_DIR kind (kind corpus|show)"""
import collections, glob, json, os, sys
from lxml import etree
out_p, bdir, hdir, kind = sys.argv[1:5]
ALLOWED = {"protein/gene-name", "protein-location/label-type"}
res = {"files": {}, "unexplained": [], "totals": collections.Counter()}
def pairs():
    if kind == "corpus":
        for p in sorted(glob.glob(bdir + "/*.pwml")):
            yield "corpus/" + os.path.basename(p).split(".")[0], p, hdir + "/" + os.path.basename(p)
    else:
        for d in sorted(glob.glob(bdir + "/*/pathway.pwml")):
            s = os.path.basename(os.path.dirname(d))
            yield "show/" + s, d, hdir + "/" + s + "/pathway.pwml"
def walk(a, b, chg, label):
    if a.tag != b.tag or len(a) != len(b):
        res["unexplained"].append([label, "structure differs at " + str(a.tag)]); return
    if (a.text or "").strip() != (b.text or "").strip() or dict(a.attrib) != dict(b.attrib):
        par = a.getparent().tag if a.getparent() is not None else ""
        chg[par + "/" + a.tag + ": " + (a.text or "").strip()[:30] + " -> " + (b.text or "").strip()[:30]] += 1
    for x, y in zip(a, b): walk(x, y, chg, label)
for label, bp, hp in pairs():
    res["totals"]["files"] += 1
    if not os.path.exists(hp):
        res["unexplained"].append([label, "head file missing"]); continue
    bt, ht = open(bp, "rb").read(), open(hp, "rb").read()
    if bt == ht:
        res["totals"]["identical"] += 1; continue
    br, hr = etree.fromstring(bt), etree.fromstring(ht)
    cb = collections.Counter(e.tag for e in br.iter() if isinstance(e.tag, str))
    ch = collections.Counter(e.tag for e in hr.iter() if isinstance(e.tag, str))
    if cb != ch: res["unexplained"].append([label, "element counts differ"])
    chg = collections.Counter()
    walk(br, hr, chg, label)
    res["files"][label] = dict(chg)
    for k, n in chg.items():
        res["totals"]["changed_" + k.split(":")[0]] += n
        if k.split(":")[0] not in ALLOWED: res["unexplained"].append([label, k, n])
        # id sanity: label-type must go subunit -> gene only
        if k.startswith("protein-location/label-type") and k != "protein-location/label-type: subunit -> gene":
            res["unexplained"].append([label, k, n])
res["totals"] = dict(res["totals"])
json.dump(res, open(out_p, "w", encoding="utf-8"), indent=1)
print(json.dumps(res["totals"], indent=1)); print("unexplained:", len(res["unexplained"]))
for u in res["unexplained"][:20]: print(u)
