import json
runs = [x for x in json.load(open("C:/t/ev-cm/runlist.json", encoding="utf-8")) if x["q"]]
for r in runs:
    try: d = json.load(open(r["dir"] + "/final_mapped.json", encoding="utf-8"))
    except Exception: continue
    for p in (d.get("entities") or {}).get("proteins") or []:
        if p.get("name") in ("HvLAC1", "CYP79D71"):
            print(r["dir"][-60:], json.dumps({"gene_name": p.get("gene_name"), "mapped": p.get("mapped_ids"), "enr": p.get("enrichment")})[:900]); break
