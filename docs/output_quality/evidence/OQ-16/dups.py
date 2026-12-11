import json
B = "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict/"
for fn in ("final_mapped.json", "merged_payload.json"):
    p = json.load(open(B + fn, encoding="utf-8"))
    for kind in ("compounds", "proteins", "complexes", "nucleic_acids"):
        for i, r in enumerate((p.get("entities") or {}).get(kind) or []):
            n = (r.get("name") or "")
            if "dethiobiotin" in n.lower() or "pelarg" in n.lower() or "aminopel" in n.lower():
                print(fn, kind, i, repr(n), "rejected=", (r.get("mapping_meta") or {}).get("rejected_mapped_ids"),
                      "meta keys=", sorted((r.get("mapping_meta") or {}).keys()))
