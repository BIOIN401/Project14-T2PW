import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
for i, c in enumerate(p["entities"]["compounds"]):
    k = (((c.get("enrichment") or {}).get("compound") or {}).get("kegg") or {}).get("cross_references") or {}
    if k.get("pubchem_sid") or k.get("pubchem_id"):
        print(i, c.get("name"), "pubchem_cid=", c.get("pubchem_cid"), "mapped.pubchem=", (c.get("mapped_ids") or {}).get("pubchem"),
              "kegg SID=", k.get("pubchem_sid") or k.get("pubchem_id"), "db_row.pubchem=", (c.get("db_row") or {}).get("pubchem_cid"))
