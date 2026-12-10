"""OQ-40 Step 1 hit rates over the four study runs (HTTP reads through the cached fetcher, no LLM).
For each unique MAIN (non-side) participant of a reaction in final_mapped.json:
  has_row_id   : the compound row carries a ChEBI id
  exact_hit    : that id, as it stands, is a participant of at least one Rhea record (Rhea search chebi:<id>, limit 100)
  family_hit   : the id or one of its conjugate-acid/base/tautomer forms is
  verified_id  : the stage's own identification (row id confirmed by ChEBI names, else exact-name lookup) found any id
Writes hitrate.json beside this script's replay dir."""
import json
import os
import sys
import time
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-40/src")
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.clean_model.fill.http import Throttle, UrllibFetcher  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
TODAY = time.strftime("%Y-%m-%d")
cache = Cache()
fetcher = UrllibFetcher(throttle=Throttle(interval=1.0))
result = {}
for slug, rel in RUNS.items():
    payload = json.loads((LEGS / rel / "final_mapped.json").read_text(encoding="utf-8"))
    net = R._Net(fetcher, cache, TODAY)
    chebi = R._Chebi(net)
    run = R._Run(payload, net, chebi)
    seen = {}
    for rx in payload.get("processes", {}).get("reactions", []):
        for side in ("inputs", "outputs"):
            for m in R._stated(run, rx.get(side)):
                if m.main:
                    seen.setdefault(R._nk(m.label), m)
    rows = []
    for key, m in seen.items():
        rid = R._row_chebi(m.row) if m.row else []
        exact = fam = False
        for i in rid[:1]:
            try:
                recs = run.search(f"chebi:{i}", 100) or []
            except Exception:
                recs = []
            fids = set(chebi.family(i)) | {i}
            for r in recs:
                for p in (r.get("left") or []) + (r.get("right") or []):
                    q = str(p["molid"]).split(":", 1)[1] if str(p["molid"]).startswith("chebi:") else None
                    if q == i:
                        exact = True
                    if q in fids:
                        fam = True
        rows.append({"name": m.label, "row_chebi": rid, "verified_ids": m.ids, "id_source": m.id_source, "exact_hit": exact, "family_hit": fam, "notes": m.notes})
    s = {"unique_main_molecules": len(rows), "has_row_id": sum(bool(r["row_chebi"]) for r in rows),
         "row_id_exact_in_rhea": sum(r["exact_hit"] for r in rows), "row_id_family_in_rhea": sum(r["family_hit"] for r in rows),
         "stage_verified_id": sum(bool(r["verified_ids"]) for r in rows)}
    result[slug] = {"summary": s, "rows": rows}
    print(slug, s, flush=True)
tot = {k: sum(v["summary"][k] for v in result.values()) for k in next(iter(result.values()))["summary"]}
result["TOTAL"] = {"summary": tot}
print("TOTAL", tot, flush=True)
Path("C:/t/oq/OQ-40/docs/output_quality/evidence/OQ-40/hitrate.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
