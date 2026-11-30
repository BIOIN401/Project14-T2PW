"""Expected A/B removals (offline mirror of the writer): for each refused record, the PathBank id and every written id
that equals an id of the refused PathBank row."""
import json, sys, glob
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _short_name_only_pathbank_match, _to_positive_int, _plain_key
col = {(r["file"], r["i"]): r for r in json.load(open(sys.argv[1], encoding="utf-8"))}
K = {"hmdb-id": "hmdb", "kegg-id": "kegg", "chebi-id": "chebi", "pubchem-cid": "pubchem", "cas": "cas", "biocyc-id": "biocyc", "chemspider-id": "chemspider", "drugbank-id": "drugbank"}
irs = [("corpus/" + p.replace("\\", "/").split("/")[-1].split(".")[0], p) for p in glob.glob("C:/t/vis-pw8-work/replay/c12r/ir/*.pwml_ir.json")]
irs += [("show/" + p.replace("\\", "/").split("/")[-2], p) for p in glob.glob("C:/t/vis-pw12-work/show/v12r/*/pwml_ir.json") + glob.glob("C:/t/vis-pw12-work/item6/v12r/*/pwml_ir.json")]
exp = []
for label, p in sorted(irs):
    recs = [r for r in json.load(open(p, encoding="utf-8"))["entities"].get("compounds") or [] if isinstance(r, dict)]
    for i, r in enumerate(recs):
        pid = _to_positive_int(r.get("pw_compound_id") or r.get("pathbank_compound_id") or r.get("pathwhiz_id"))
        rows = _short_name_only_pathbank_match(r, r.get("db_row") if isinstance(r.get("db_row"), dict) else {}, pid)
        if rows is None: continue
        c = col[(label, i)]
        exp.append([label, r["name"], "pathbank", str(pid)])
        for tag, k in K.items():
            v = c["ids"].get(tag)
            if v and _plain_key(v.replace("CHEBI:", "")) in {_plain_key(str(x["ids"].get(k) or "").replace("CHEBI:", "")) for x in rows} - {""}:
                exp.append([label, r["name"], tag, v])
        if c["ids"].get("pwc-id"): exp.append([label, r["name"], "pwc-id", c["ids"]["pwc-id"]])
for e in exp: print(" | ".join(e))
print(len(exp), "expected removals")
json.dump(exp, open(sys.argv[2], "w", encoding="utf-8"), indent=0, ensure_ascii=False)
