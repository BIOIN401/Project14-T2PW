import sys, json, copy, hashlib
from t2pw.pipeline import process_normalizer as pn
import t2pw
R = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757", "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723",
     "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948", "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088"}
B = "C:/t/vis-runs/new1203-out/legs/"
out = open(sys.argv[1], "w", encoding="utf-8")
def P(*a):
    out.write(" ".join(str(x) for x in a) + "\n")
P("tree", t2pw.__file__)
for slug, d in R.items():
    for fn in ("merged_payload.json", "final_mapped.json"):
        p = json.load(open(B + d + "/strict/" + fn, encoding="utf-8"))
        ents = p.get("entities") or {}
        tot = 0
        for kind in ("compounds", "proteins", "complexes", "nucleic_acids"):
            rows = copy.deepcopy(ents.get(kind) or [])
            pn._dedupe_named_rows(rows)
            for r in rows:
                tot += 1
                s = json.dumps(r, sort_keys=True, ensure_ascii=False)
                P(slug, fn, kind, r.get("name"), hashlib.sha256(s.encode()).hexdigest()[:16])
                m = r.get("mapping_meta") or {}
                if fn == "final_mapped.json" and m.get("rejected_mapped_ids"):
                    P("REFUSED", slug, kind, r.get("name"), json.dumps(r, sort_keys=True, ensure_ascii=False))
        P("COUNT", slug, fn, tot)
# repro table
full = {"name": "dihydroartemisinic acid", "mapped_ids": {}, "mapping_meta": {"resolution": {"status": "novel"}, "candidates": []}}
abbr = {"name": "DHAA", "mapped_ids": {}, "mapping_meta": {"rejected_mapped_ids": {"pathbank_compound_id": "977", "kegg": "C00425"},
        "full_name": {"decision": "refused", "refused_candidate": {"pathbank_compound_id": 977}}, "identity_admission": {"withheld": ["x"]}}}
for label, a, b in (("full first", full, abbr), ("abbr first", abbr, full)):
    m = pn._merge_dicts_keep_existing(copy.deepcopy(a), copy.deepcopy(b))
    P("REPRO", label, json.dumps(m.get("mapping_meta"), sort_keys=True))
rows = [copy.deepcopy(full), copy.deepcopy(abbr)]
rows[1]["name"] = "dihydroartemisinic acid"
pn._dedupe_named_rows(rows)
P("REPRO dedupe full first", len(rows), json.dumps(rows[0].get("mapping_meta"), sort_keys=True))
out.close()
