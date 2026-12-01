"""VIS-18: classify every id the A/B (abdiff.py output) shows added / removed / changed with the VIS-13 audit verdict of
that (file, compound, id type, id). Ids outside the audited types (BioCyc, ChemSpider, DrugBank, pwc-id, short-name)
are checked against the refused record: they must belong to the compound whose PathBank id was refused (same file,
same compound, PathBank id removed). Prints the bucket totals before / after for the ambiguous-fallback ids.
usage: classify18.py ABDIFF.json OUT.json"""
import collections, json, sys

A = "C:/t/vis18/docs/webserver/evidence/VIS-13/audit/"
ab = json.load(open(sys.argv[1], encoding="utf-8"))
aud = json.load(open(A + "audit_base.json", encoding="utf-8"))
v = {(a["file"], a["compound"], a["id_type"], str(a["id"])): a["verdict"] for a in aud}
refused = {(c["file"], c["compound"]) for c in ab["changes"] if c["id_type"] == "pathbank" and c["kind"] == "removed"}
rows, tot = [], collections.Counter()
for c in ab["changes"]:
    verdict = v.get((c["file"], c["compound"], c["id_type"], c["base"]))
    if verdict is None and c["id_type"] not in ("pathbank", "hmdb-id", "kegg-id", "chebi-id", "pubchem-cid", "cas"):
        verdict = "refused-record:%s" % c["id_type"] if (c["file"], c["compound"]) in refused else "UNEXPLAINED"
    rows.append({**c, "verdict": verdict or "UNAUDITED"})
    tot[(c["kind"], c["id_type"], verdict or "UNAUDITED")] += 1
bad = [r for r in rows if r["kind"] in ("removed", "changed") and r["verdict"] in ("right", "UNEXPLAINED", "UNAUDITED")]
added = [r for r in rows if r["kind"] == "added"]
json.dump({"totals": {" | ".join(k): n for k, n in sorted(tot.items())}, "right_or_unexplained_removed": bad,
           "added": added, "rows": rows}, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k in sorted(tot):
    print(k, tot[k])
print("RIGHT/UNEXPLAINED REMOVED OR CHANGED:", len(bad))
for r in bad:
    print("  ", r)
print("ADDED:", len(added))
pb = collections.Counter(r["verdict"] for r in rows if r["id_type"] == "pathbank" and r["kind"] == "removed")
print("PathBank ids removed by verdict:", dict(pb))
print("refused compounds:", sorted({(r["file"], r["compound"]) for r in rows if r["id_type"] == "pathbank" and r["kind"] == "removed"}))
