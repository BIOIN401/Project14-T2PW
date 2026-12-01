"""Every compound whose json_to_sbml PathBank species id the head refuses, with its payload row's fallback candidate and
PathBank's own row (VIS-13's saved SELECT), so the ones outside the VIS-13 audit (runs whose PWML export fails on both
sides) can be judged. usage: sbml_extra.py AB_SBML.json REPLAY_HEAD_DIR SHOW_HEAD_DIR OUT.json"""
import json, os, sys
sys.path.insert(0, os.environ.get("T18SRC", "C:/t/vis18/src"))
from t2pw.mapping import compound_confirm as cc

ab, rh, sh, out = sys.argv[1:5]
allc = {str(r["id"]): r for r in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))}
rows = []
for r in json.load(open(ab, encoding="utf-8"))["removed"]:
    f, kind, sid = r["file"], r["kind"], r["id"]
    if kind != "pw:species_id" or 29000 <= int(sid) < 29100:  # VIS-17 local counter ids
        continue
    parts = f.split("/")
    p = (rh + "/sbml/" + parts[1] + ".payload.json") if parts[0] == "corpus" else (sh + "/" + parts[1] + "/final_payload.json")
    pay = json.load(open(p, encoding="utf-8"))
    row = next(x for x in pay["entities"]["compounds"] if x.get("name") == r["owner"][1])
    meta = row.get("mapping_meta") or {}
    cand = (meta.get("candidates") or [{}])[0]
    db = allc.get(str(sid)) or {}
    rows.append({"file": f, "name": row.get("name"), "pid": int(sid), "cand": cand.get("name"), "score": cand.get("score"),
                 "status": (meta.get("resolution") or {}).get("status"), "step": (meta.get("resolution") or {}).get("order_step"),
                 "rec_ids": {k: sorted(v) for k, v in cc._record_ids(row).items() if v}, "cand_ids": cand.get("mapped_ids"),
                 "pb_synonyms": (db.get("synonyms") or "")[:400], "newrun": cc.confirm_candidate(row, {**cand, "synonyms": db.get("synonyms") or ""})})
json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for x in rows:
    print(json.dumps(x, ensure_ascii=False))
