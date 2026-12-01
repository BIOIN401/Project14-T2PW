"""Print selected PathBank rows from VIS-13's saved SELECT and their short-name list membership. usage: rows.py ID..."""
import json, sys
ids = {int(x) for x in sys.argv[1:]}
lists = json.load(open("C:/t/vis19/data/pathbank_short_names.json", encoding="utf-8"))
for row in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8")):
    if int(row["id"]) in ids:
        cid = int(row["id"])
        print(cid, repr(row.get("name")), repr(row.get("short_name")), row.get("hmdb_id"), row.get("kegg_id"), row.get("chebi_id"),
              row.get("moldb_inchikey"), [n for n in ("not_synonym", "owned", "shared", "curated") if cid in set(lists[n])], str(row.get("synonyms") or "")[:120])
