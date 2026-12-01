"""VIS-18 offline evaluation: every written PathBank id of the VIS-13 audit (corpus + showcases), its IR record at base
(VIS-17 head replays = 9c559e30 code), whether it is an ambiguous-fallback id (signature), and what the confirmation
function says: as stored (candidate without synonyms) and as a new run would hold it (candidate + PathBank synonyms
from VIS-13's saved read-only SELECT). usage: eval18.py OUT.json [IRROOT_CORPUS IRROOT_SHOW]"""
import collections, json, os, sys
sys.path.insert(0, os.environ.get("T18SRC", "C:/t/vis18/src"))
from t2pw.mapping import compound_confirm as cc

A = "C:/t/vis18/docs/webserver/evidence/VIS-13/audit/"
out = sys.argv[1]
irc = sys.argv[2] if len(sys.argv) > 2 else "C:/t/vis17-work/replay/c17head/ir"
irs = sys.argv[3] if len(sys.argv) > 3 else "C:/t/vis17-work/show/head"
col = json.load(open(A + "collect_base.json", encoding="utf-8"))
aud = json.load(open(A + "audit_base.json", encoding="utf-8"))
v = {(a["file"], a["compound"], a["id"]): a["verdict"] for a in aud if a["id_type"] == "pathbank"}
allc = {str(r["id"]): r for r in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))}
cache = {}


def ir_recs(f):
    if f not in cache:
        p = (irc + "/" + f.split("/")[1] + ".pwml_ir.json") if f.startswith("corpus/") else (irs + "/" + f.split("/")[1] + "/pwml_ir.json")
        cache[f] = [r for r in json.load(open(p, encoding="utf-8"))["entities"]["compounds"] if isinstance(r, dict)]
    return cache[f]


def pid_of(rec):
    for keys in (["pw_compound_id", "pathbank_compound_id"], ["pathwhiz_id"]):
        for k in keys:
            x = cc._to_int(rec.get(k))
            if x:
                return x
    return None


rows, c = [], collections.Counter()
for r in col:
    if not r["pathbank_id"]:
        continue
    rec = ir_recs(r["file"])[r["i"]]
    assert rec.get("name") == r["ir_name"], (r["file"], r["i"], rec.get("name"), r["ir_name"])
    pid = pid_of(rec)
    res = r["resolution"] or {}
    bucket = not (res.get("status") == "matched" or str(r["meta_pid"] or "") == str(r["pathbank_id"]))
    meta = rec.get("mapping_meta") or {}
    cands = [x for x in meta.get("candidates") or [] if isinstance(x, dict)]
    sig = cc.fallback_candidate(rec, pid) is not None
    verdict = v[(r["file"], r["name"], str(r["pathbank_id"]))]
    item = {"file": r["file"], "i": r["i"], "name": rec.get("name"), "pid": pid, "verdict": verdict, "bucket": bucket, "sig": sig}
    if sig:
        cand = dict(cands[0])
        item["cand"] = cand.get("name")
        item["stored"] = cc.confirm_candidate(rec, cand)
        row = allc.get(str(pid)) or {}
        item["newrun"] = cc.confirm_candidate(rec, {**cand, "synonyms": row.get("synonyms") or "",
                                                     "moldb_inchikey": row.get("moldb_inchikey")})
        item["rec_ids"] = {k: sorted(x) for k, x in cc._record_ids(rec).items() if x}
        item["cand_ids"] = {k: cand.get("mapped_ids", {}).get(k) for k in ("kegg", "chebi", "hmdb") if cand.get("mapped_ids", {}).get(k)}
        item["syn"] = rec.get("synonyms") or []
        item["order_step"] = (meta.get("resolution") or {}).get("order_step")
    c[("bucket" if bucket else "stamped", "sig" if sig else "-", verdict)] += 1
    rows.append(item)
json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k in sorted(c):
    print(k, c[k])
for mode in ("stored", "newrun"):
    t = collections.Counter((x[mode] or "REFUSED", x["verdict"]) for x in rows if x["sig"])
    print("==", mode)
    for k in sorted(t):
        print(" ", k, t[k])
    for vv in ("right", "doubtful"):
        print("  refused", vv, sorted({x["name"] for x in rows if x["sig"] and not x[mode] and x["verdict"] == vv}))
    print("  kept wrong", sorted({(x["name"], x["cand"], x[mode]) for x in rows if x["sig"] and x[mode] and x["verdict"] == "wrong"}))
