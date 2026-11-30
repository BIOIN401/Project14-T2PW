"""VIS-15 audit of written PubChem CIDs: every pubchem-cid entry of the VIS-13 audit (audit_base.json, 445 ids at base
694d4746) looked up in the base (357f73c5) and head PWMLs: still written / absent / changed. Plus any head pubchem-cid
that is not in the audit. usage: audit15.py AUDIT.json BASE_CORPUS HEAD_CORPUS BASE_SHOW HEAD_SHOW OUT.json"""
import json, os, sys, collections
from lxml import etree
audit, bc, hc, bs, hs, outp = sys.argv[1:7]
def path(root_c, root_s, f):
    kind, n = f.split("/", 1)
    return (root_c + "/" + n + ".pwml") if kind == "corpus" else (root_s + "/" + n + "/pathway.pwml")
def comps(p):
    r = etree.parse(p).getroot()
    return [(c.findtext("name") or "", (c.findtext("pubchem-cid") or "").strip()) for c in r.iter("compound")
            if c.getparent() is not None and c.getparent().tag == "compounds"]
rows = [a for a in json.load(open(audit, encoding="utf-8")) if a["id_type"] == "pubchem-cid"]
files = sorted({a["file"] for a in rows})
out = []; tally = collections.Counter()
for f in files:
    B, H = comps(path(bc, bs, f)), comps(path(hc, hs, f))
    assert [n for n, _ in B] == [n for n, _ in H], f
    used_b, used_h = set(), set()
    for a in [x for x in rows if x["file"] == f]:
        ib = next((i for i, (n, v) in enumerate(B) if n == a["compound"] and v == a["id"] and i not in used_b), None)
        if ib is None:
            st, new = "absent_at_base", None
        else:
            used_b.add(ib); used_h.add(ib); new = H[ib][1]
            st = "unchanged" if new == a["id"] else ("absent" if new == "" else "changed")
        out.append({**a, "head_status": st, "head_value": new}); tally[(a["verdict"], st)] += 1
    for i, ((n, vb), (_, vh)) in enumerate(zip(B, H)):
        if i not in used_b and vb != vh:
            out.append({"file": f, "compound": n, "id_type": "pubchem-cid", "id": vb, "verdict": "NOT_IN_AUDIT",
                        "head_status": "changed", "head_value": vh}); tally[("NOT_IN_AUDIT", "changed")] += 1
for k in sorted(tally): print(k, tally[k])
json.dump({"tally": {"%s|%s" % k: v for k, v in tally.items()}, "rows": out}, open(outp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
