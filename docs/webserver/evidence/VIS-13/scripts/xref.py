import json, sys
col = json.load(open(sys.argv[1], encoding="utf-8")); cl = json.load(open(sys.argv[2], encoding="utf-8")); db = json.load(open(sys.argv[3], encoding="utf-8"))
by = {(r["file"], r["i"]): r for r in col}
M = {"hmdb-id": "hmdb_id", "kegg-id": "kegg_id", "chebi-id": "chebi_id", "pubchem-cid": "pubchem_cid", "cas": "cas"}
seen = set()
for it in cl:
    lv = it["levels"].get("pathbank")
    if not lv or lv == "name": continue
    r = by[(it["file"], it["i"])]
    if (r["name"], r["pathbank_id"]) in seen: continue
    seen.add((r["name"], r["pathbank_id"]))
    row = db["by_id"][str(r["pathbank_id"])]
    agree = [k for k, c in M.items() if r["ids"].get(k) and str(row.get(c) or "").replace("CHEBI:", "") == r["ids"][k].replace("CHEBI:", "")]
    cand = next((c for c in r["candidates"] if str(c["pathbank_compound_id"]) == str(r["pathbank_id"])), {})
    print(r["name"], "|", row["name"], "| written", r["ids"], "| agree", agree, "| cand_ids", cand.get("mapped_ids"))
