"""Review 2 reproduction rv2_chebi_gap_real.py, run on the committed tree (tree_r5) and the read-only warm-cache copy. The ChEBI-gap hole on real data: replay artemisinin and urea_cycle with the read-only warm cache, but with the ChEBI records of
NAD(+) (57540) and NADH (57945) unanswered (as when the live budget runs out before they are fetched). No fetcher, no LLM.
Before: ALDH1 DHAO->DHAA and GDH2 are several_fitting_records (NAD vs NADP). What now?"""
import copy
import json
import os
import sys
from pathlib import Path

HERE = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_RHEA_ANCHORING"] = "1"
sys.path.insert(0, str(HERE / "tree_r5" / "src"))
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.clean_model.fill.cache import Cache, request_key  # noqa: E402
from t2pw.clean_model.fill import sources as S  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

HIDE = {request_key("json", f"{S.CHEBI}{i}/", None) for i in ("57540", "57945")}


class GapCache(Cache):
    def get(self, key):
        return None if key in HIDE else super().get(key)

    def put(self, *a, **k):
        pass


LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {"urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
        "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}
for slug, rel in RUNS.items():
    p = json.loads((LEGS / rel / "final_mapped.json").read_text(encoding="utf-8"))
    rep = R.anchor_reactions(p, {"fetcher": None, "cache": GapCache(str(HERE / "cache_r5_ro")), "today": "2026-12-10", "offline": True, "state": {}})
    print("==", slug, {k: rep[k] for k in ("anchored_specific", "anchored_generic", "not_anchored", "participants_added")})
    for rx in p["processes"]["reactions"]:
        c = rx.get("completion") or {}
        if "dehydrogenase" in str(rx.get("name")).lower() or "DHAO to DHAA" in str(rx.get("name")):
            print("  ", rx["name"], "->", c.get("source"), c.get("reason"), c.get("rhea_id"), c.get("chosen_by"), c.get("equation"), "| added", [q["name"] for q in c.get("participants") or [] if q.get("added")])
