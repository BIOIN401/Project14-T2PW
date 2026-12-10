"""OQ-40 review-3 replay over the four study runs, on the COMMITTED tree (git archive export rr/tree_r6): the stage with the switch ON,
a copy of the warm cache used read-only (the fetcher refuses every request, so nothing is fetched and nothing is written), no LLM.
Writes to rr/replay_r6/<name>/. Prints idempotence and per-pathway counts."""
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_RHEA_ANCHORING"] = "1"
HERE = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")
sys.path.insert(0, str(HERE / "tree_r6" / "src"))
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.clean_model.fill.http import FetchError  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

assert str(R.__file__).replace("\\", "/").startswith(str(HERE / "tree_r6").replace("\\", "/")), R.__file__
LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
OUT = HERE / "replay_r6"
CACHE = str(HERE / "cache_r6_ro")
TODAY = time.strftime("%Y-%m-%d")


class CachedOnly:
    refused = 0
    circuit_open = False

    def get_json(self, url, params=None):
        raise FetchError("cached only")

    get_text = get_json


print("tree", R.__file__, "head", (HERE / "tree_r6.head").read_text().strip(), flush=True)
for name in sys.argv[1:] or list(RUNS):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    payload = json.loads((LEGS / RUNS[name] / "final_mapped.json").read_text(encoding="utf-8"))
    cache = Cache(CACHE)
    t0 = time.time()
    after = copy.deepcopy(payload)
    ctx = {"fetcher": CachedOnly(), "cache": cache, "today": TODAY, "paper_text": None, "chat_fn": None, "offline": True, "state": {}, "organism": ""}
    rep = R.anchor_reactions(after, ctx)
    (d / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "payload_after.json").write_text(json.dumps(after, indent=1, ensure_ascii=False), encoding="utf-8")
    print(name, "stage", {k: v for k, v in rep.items() if k not in ("details",)}, round(time.time() - t0), "s", flush=True)
    again = copy.deepcopy(after)
    R.anchor_reactions(again, ctx)
    print(name, "idempotent:", again == after, flush=True)
print("done", flush=True)
