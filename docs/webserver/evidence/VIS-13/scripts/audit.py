"""VIS-13 audit table: every database id written for a compound in the corpus + showcase PWMLs (base), with a verdict.
PathBank id: right when our written name agrees with the row's own name (writer's VIS-9 rule), else the eye verdict
(verdicts.json; a name that agrees only through a PathBank synonym is listed there too). External id: wrong when it is a
KEGG PubChem SUBSTANCE id written as a CID (sid.py) or equals the id of a wrong / doubtful PathBank row of the same
record; right when a PathBank row carrying it names our compound; eye verdicts in ext_verdicts.json; 'unchecked' when no
record on disk names it. usage: audit.py COLLECT CLASSIFY DBROWS SID VERDICTS EXT_VERDICTS OUT.json OUT.tsv"""
import json, sys, collections
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _same_compound_name
col, cl, db, sid, ver, ev = [json.load(open(p, encoding="utf-8")) for p in sys.argv[1:7]]
by = {(r["file"], r["i"]): r for r in col}
sids = {(s["file"], s["name"], s["pubchem"]) for s in sid}
M = {"hmdb-id": "hmdb_id", "kegg-id": "kegg_id", "chebi-id": "chebi_id", "pubchem-cid": "pubchem_cid", "cas": "cas"}
out = []; cnt = collections.Counter(); missing = set()
for it in cl:
    r = by[(it["file"], it["i"])]
    pv = None
    if r["pathbank_id"]:
        row = db["by_id"][str(r["pathbank_id"])]
        k = "%s|%s" % (r["name"], r["pathbank_id"])
        if k in ver["pathbank"]:
            pv, why = ver["pathbank"][k]
        elif any(_same_compound_name(o, row["name"]) for o in (r["name"], r["ir_name"]) if o):
            pv, why = "right", "name agrees"
        else:
            pv, why = "MISSING", ""; missing.add(k)
        out.append({"file": r["file"], "compound": r["name"], "id_type": "pathbank", "id": str(r["pathbank_id"]), "record": row["name"], "verdict": pv, "why": why})
    for t in M:
        v = r["ids"].get(t)
        if not v: continue
        lv = it["levels"].get(t); recs = it["records"][t]["pb_rows"]
        k = "%s|%s|%s" % (r["name"], t, v)
        if t == "pubchem-cid" and (r["file"], r["ir_name"], v) in sids:
            vv, why = "wrong", "KEGG PubChem SUBSTANCE id written as a CID"
        elif k in ev:
            vv, why = ev[k]
        elif pv in ("wrong", "doubtful") and v.replace("CHEBI:", "") == str(db["by_id"][str(r["pathbank_id"])].get(M[t]) or "").replace("CHEBI:", ""):
            vv, why = pv, "the id of the %s PathBank row" % pv
        elif lv in ("name", "syn"):
            vv, why = ("wrong", "names the record's wrong compound") if pv == "wrong" else ("right", "a PathBank row with this id names our compound")
        elif lv == "unknown":
            vv, why = "unchecked", "no record on disk"
        else:
            vv, why = "MISSING", ""; missing.add(k)
        out.append({"file": r["file"], "compound": r["name"], "id_type": t, "id": v, "record": "; ".join(n for _, n in recs[:2]), "verdict": vv, "why": why})
for o in out: cnt[(o["id_type"], o["verdict"])] += 1
for k in sorted(cnt): print(k, cnt[k])
print("MISSING verdicts:", sorted(missing))
json.dump(out, open(sys.argv[7], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with open(sys.argv[8], "w", encoding="utf-8") as f:
    f.write("file\tcompound\tid_type\tid\trecord_name\tverdict\twhy\n")
    for o in out:
        if o["verdict"] != "right" or o["why"] != "name agrees":
            f.write("\t".join([o["file"], o["compound"], o["id_type"], o["id"], o["record"], o["verdict"], o["why"]]) + "\n")
