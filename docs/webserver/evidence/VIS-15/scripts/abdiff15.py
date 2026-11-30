"""VIS-15 A/B: base vs head PWMLs, parallel element walk. Every differing element (text or attribute) is listed as
(file, compound name, tag, old, new); element counts (every tag) must be equal; any change outside <compound>/pubchem-cid
is 'unexplained'. usage: abdiff15.py OUT.json BASE_CORPUS_PWML_DIR HEAD_CORPUS_PWML_DIR BASE_SHOW_DIR HEAD_SHOW_DIR"""
import glob, json, os, sys, collections
from lxml import etree
out_path, bc, hc, bs, hs = sys.argv[1:6]
def pairs():
    for p in sorted(glob.glob(bc + "/*.pwml"), key=lambda x: int(os.path.basename(x).split(".")[0])):
        n = os.path.basename(p).split(".")[0]
        yield "corpus/" + n, p, hc + "/" + n + ".pwml"
    for p in sorted(glob.glob(bs + "/*/pathway.pwml")):
        s = os.path.basename(os.path.dirname(p))
        yield "show/" + s, p, hs + "/" + s + "/pathway.pwml"
res = {"files": 0, "identical": 0, "differ": [], "changes": [], "unexplained": [], "count_mismatch": [], "missing_head": []}
pertag = collections.Counter()
for label, bp, hp in pairs():
    res["files"] += 1
    if not os.path.exists(hp):
        res["missing_head"].append(label); continue
    bb, hb = open(bp, "rb").read(), open(hp, "rb").read()
    if bb == hb:
        res["identical"] += 1; continue
    res["differ"].append(label)
    br, hr = etree.fromstring(bb), etree.fromstring(hb)
    be = [e for e in br.iter() if isinstance(e.tag, str)]; he = [e for e in hr.iter() if isinstance(e.tag, str)]
    cb = collections.Counter(e.tag for e in be); ch = collections.Counter(e.tag for e in he)
    if cb != ch:
        res["count_mismatch"].append([label, {k: [cb[k], ch[k]] for k in set(cb) | set(ch) if cb[k] != ch[k]}]); continue
    for x, y in zip(be, he):
        if x.tag != y.tag:
            res["unexplained"].append([label, "tag order", x.tag, y.tag]); break
        xt, yt = (x.text or "").strip() if len(x) == 0 else "", (y.text or "").strip() if len(y) == 0 else ""
        if xt != yt or dict(x.attrib) != dict(y.attrib):
            par = x.getparent()
            name = par.findtext("name") if par is not None else None
            ptag = par.tag if par is not None else ""
            ch_ = {"file": label, "parent": ptag, "name": name, "tag": x.tag, "old": xt, "new": yt,
                   "attrs": [dict(x.attrib), dict(y.attrib)] if dict(x.attrib) != dict(y.attrib) else None}
            pertag["%s/%s" % (ptag, x.tag)] += 1
            if ptag == "compound" and x.tag == "pubchem-cid" and (ch_["attrs"] is None or ch_["attrs"] == [{}, {"nil": "true"}]):
                res["changes"].append(ch_)
            else:
                res["unexplained"].append(ch_)
res["per_tag"] = dict(pertag)
kinds = collections.Counter("removed" if c["new"] == "" else "added" if c["old"] == "" else "changed" for c in res["changes"])
res["kinds"] = dict(kinds)
json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()})
