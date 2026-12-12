"""usage: count.py  (run with PYTHONPATH=<src>); prints reaction counts and names per fixture with the stage ON."""
import copy, json, os, socket, sys
from pathlib import Path
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_CONSOLIDATION"] = "1"
sys.stdout.reconfigure(encoding="utf-8")
def _no_net(*a, **k):
    raise RuntimeError("NETWORK USED")
socket.socket.connect = _no_net
from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_reactions as R

class ROCache(Cache):
    def put(self, *a, **k):
        pass

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757", "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948", "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088"}
FIX = {"irino-h1.stage1": "C:/t/oq/OQ-30/docs/output_quality/evidence/OQ-30/live/irino-h1.stage1.json",
       "irino-h1.folded": "C:/t/oq/OQ-30/docs/output_quality/evidence/OQ-30/r8/irino-h1.folded.json"}
items = [(k, Path(v)) for k, v in FIX.items()] + [(k, LEGS / v / "strict" / "final_mapped.json") for k, v in RUNS.items()]
for slug, path in items:
    p = json.loads(path.read_text(encoding="utf-8"))
    if "processes" not in p and isinstance(p.get("payload"), dict):
        p = p["payload"]
    paper = ""
    if slug in RUNS:
        paper = (LEGS / RUNS[slug] / "01_source_text.txt").read_text(encoding="utf-8")
    n0 = len(p["processes"]["reactions"])
    ctx = {"fetcher": None, "cache": ROCache("C:/t/vis-runs/oqkit/rhea_cache"), "today": "2026-12-01", "paper_text": paper, "chat_fn": None, "offline": True, "state": {}, "organism": ""}
    R.consolidate_reactions(p, ctx)
    rs = p["processes"]["reactions"]
    print(f"{slug}: reactions {n0} -> {len(rs)}")
    if slug.startswith("irino-h1"):
        for r in rs:
            print("   ", r.get("name"), "|", r.get("outputs"), "|", [a.get("entity") for a in r.get("enzymes") or []])
    else:
        print("   NAMES", json.dumps(sorted(str(r.get("name")) for r in rs)))
