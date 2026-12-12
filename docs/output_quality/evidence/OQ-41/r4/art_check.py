import copy, json, os, socket, sys
from pathlib import Path
os.environ.update({"T2PW_OFFLINE_CURATOR": "1", "T2PW_CONSOLIDATION": "1", "T2PW_RHEA_ANCHORING": "1"})
sys.stdout.reconfigure(encoding="utf-8")
socket.socket.connect = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("NET"))
from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_reactions as R
class C(Cache):
    def put(self, *a, **k): pass
rel = "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"
L = Path("C:/t/vis-runs/new1203-out/legs")
p = json.loads((L / rel / "final_mapped.json").read_text(encoding="utf-8"))
ctx = {"fetcher": None, "cache": C("C:/t/vis-runs/oqkit/rhea_cache"), "today": "2026-12-01", "paper_text": (L / rel.rsplit("/strict", 1)[0] / "01_source_text.txt").read_text(encoding="utf-8"), "chat_fn": None, "offline": True, "state": {}, "organism": ""}
R.anchor_reactions(p, ctx)
R.consolidate_reactions(p, ctx)
for r in p["processes"]["reactions"]:
    if r.get("reversible") or "AaDHAADH" in json.dumps(r.get("enzymes")):
        print(r["name"], "| rev", r.get("reversible"), "| ev", r.get("reversible_evidence"))
        print("   enz", [(a["entity"], a.get("provenance"), a.get("confidence"), a.get("alternative_group")) for a in r["enzymes"]])
