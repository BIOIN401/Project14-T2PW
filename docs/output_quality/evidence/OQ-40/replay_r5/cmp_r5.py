"""replay_r4 (code 9d1142e2) against replay_r5 (code bba62772), per reaction: outcome, reason, rhea id. usage: cmp_r5.py <out.json>"""
import json
import sys
from pathlib import Path

H = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")
out = []
tot = {"r4": {}, "r5": {}}
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    a = json.loads((H / "replay_r4" / slug / "payload_after.json").read_text(encoding="utf-8"))["processes"]["reactions"]
    b = json.loads((H / "replay_r5" / slug / "payload_after.json").read_text(encoding="utf-8"))["processes"]["reactions"]
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        ca, cb = ra.get("completion") or {}, rb.get("completion") or {}
        ka = (ca.get("source"), ca.get("rhea_id") or ca.get("reason"))
        kb = (cb.get("source"), cb.get("rhea_id") or cb.get("reason"))
        for t, k in (("r4", ka), ("r5", kb)):
            tot[t][k[0]] = tot[t].get(k[0], 0) + 1
        if ka != kb:
            out.append({"pathway": slug, "reaction": rb.get("name"), "enzymes": [e.get("entity") for e in rb.get("enzymes") or []], "r4": ka, "r5": kb,
                        "r5_detail": cb.get("detail"), "r4_added": [p["name"] for p in ca.get("participants", []) if p.get("added")]})
res = {"totals_by_source": tot, "changed": out}
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
