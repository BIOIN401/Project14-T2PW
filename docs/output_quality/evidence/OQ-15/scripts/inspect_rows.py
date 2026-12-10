import json
import sys
sys.path[:0] = ["C:/t/oq/OQ-15/src"]
from pathlib import Path
from t2pw.mapping.compound_confirm import confirm_candidate
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = Path("C:/t/oq/OQ-15")
CASES = {
    "runs/2026-07-27_1623/papers/PMC12312563__structures-of-listeria-monocytogenes-mend-in-th/strict/final_mapped.json": ["intermediate I", "intermediate II"],
    "runs/2026-07-28_0919/papers/PMC12444477__the-regulation-of-lipid-a-biosynthesis/strict/final_mapped.json": ["glycerol-3-phosphate", "PE", "PGP"],
    "runs_verify/2026-08-25_1216/papers/PMC12856317/strict/final_mapped.json": ["pyridoxal 5-phosphate"],
}
for leg, names in CASES.items():
    p = json.loads((R / leg).read_text(encoding="utf-8"))
    for r in p["entities"]["compounds"]:
        if r.get("name") in names:
            m = r.get("mapping_meta") or {}
            c = (m.get("candidates") or [{}])
            print("ROW", repr(r["name"]), "synonyms", r.get("synonyms"), "status", (m.get("resolution") or {}).get("status"),
                  "row_pid", r.get("pathbank_compound_id"), "meta_pid", m.get("pathbank_compound_id"), "mapped_pid", (r.get("mapped_ids") or {}).get("pathbank_compound_id"))
            for k in c[:3]:
                print("    cand", k.get("pathbank_compound_id"), repr(k.get("name")), k.get("short_name"), k.get("score"), "confirm=", confirm_candidate(r, k))
