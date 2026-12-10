"""OQ-40 review-1 replay over the four study runs: the stage with the switch ON, the warm cache copy, the real fetcher only for what is
not cached, no LLM. Writes to C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r4/<name>/. Prints idempotence and per-pathway counts."""
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_RHEA_ANCHORING"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-40/src")
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.clean_model.fill.http import FetchError, Throttle, UrllibFetcher  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
OUT = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r4")
CACHE = "C:/t/vis-runs/scratch/oq/OQ-40/clean_model_cache_oq40"
TODAY = time.strftime("%Y-%m-%d")


class CachedOnly:
    refused = 0
    circuit_open = False

    def get_json(self, url, params=None):
        raise FetchError("cached only")

    get_text = get_json


for name in sys.argv[1:] or list(RUNS):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    payload = json.loads((LEGS / RUNS[name] / "final_mapped.json").read_text(encoding="utf-8"))
    cache = Cache(CACHE)
    fetcher = UrllibFetcher(throttle=Throttle(interval=1.0))
    t0 = time.time()
    after = copy.deepcopy(payload)
    ctx = {"fetcher": fetcher, "cache": cache, "today": TODAY, "paper_text": None, "chat_fn": None, "offline": True, "state": {}, "organism": ""}
    rep = R.anchor_reactions(after, ctx)
    (d / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "payload_after.json").write_text(json.dumps(after, indent=1, ensure_ascii=False), encoding="utf-8")
    print(name, "stage", {k: v for k, v in rep.items() if k not in ("details",)}, round(time.time() - t0), "s", flush=True)
    again = copy.deepcopy(after)
    R.anchor_reactions(again, {**ctx, "fetcher": CachedOnly()})
    print(name, "idempotent:", again == after, flush=True)
print("done", flush=True)
