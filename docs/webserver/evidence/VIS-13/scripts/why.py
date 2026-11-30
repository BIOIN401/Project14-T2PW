import json, sys
D = json.load(open(sys.argv[1])); NS, CON, CUR = set(D["not_synonym"]), set(D["contested"]), set(D["curated"])
rows = {int(r["id"]): r for r in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))}
for p in [15980, 58034, 41234, 14804, 629, 6344, 15706, 104621, 7738, 109267, 40034, 108635]:
    r = rows[p]; print(p, r["name"][:30], "|short", r["short_name"], "| ns", p in NS, "con", p in CON, "cur", p in CUR, "| ids", r["hmdb_id"], r["kegg_id"], r["chebi_id"], (r["moldb_inchikey"] or "")[:14])
