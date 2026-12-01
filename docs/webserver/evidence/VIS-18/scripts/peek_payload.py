"""Print the stored final_mapped.json compound row(s) of corpus idx for given names (keys + mapping_meta summary)."""
import json, sys
idx, names = int(sys.argv[1]), set(sys.argv[2:])
runs = [x for x in json.load(open("C:/t/ev-cm/runlist.json", encoding="utf-8")) if x["q"]]
d = runs[idx]["dir"]
print("DIR", d)
p = json.load(open(d + "/final_mapped.json", encoding="utf-8"))
for r in p["entities"]["compounds"]:
    if r.get("name") in names:
        mm = r.get("mapping_meta") or {}
        out = {k: v for k, v in r.items() if k not in ("mapping_meta", "enrichment")}
        out["mm"] = {k: v for k, v in mm.items() if k != "candidates"}
        out["cands"] = mm.get("candidates")
        enr = r.get("enrichment") or {}
        out["enrichment_keys"] = {k: list((v or {}).keys()) if isinstance(v, dict) else v for k, v in enr.items()}
        print(json.dumps(out, ensure_ascii=False, indent=1, default=str)[:6000])
        print(json.dumps(enr, ensure_ascii=False, default=str)[:3000])
