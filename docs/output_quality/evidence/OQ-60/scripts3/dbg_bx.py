"""dbg_bx.py <tree> <payload.json|-> <run_dir>: why is BioX (biotin) not put back on its step with a staged payload."""
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
tree, payload, rd = sys.argv[1:4]
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.vision.payload import norm, recover_for_output  # noqa: E402

fm = json.loads((Path(rd) / "final_mapped.json" if payload == "-" else Path(payload)).read_text(encoding="utf-8"))
merged = json.loads((Path(rd) / "merged_payload.json").read_text(encoding="utf-8"))
print("base step names:", [(b, r.get("name")) for b in ("reactions", "transports") for r in fm["processes"].get(b, [])][:12])
print("merged step names:", [(b, r.get("name")) for b in ("reactions", "transports") for r in merged["processes"].get(b, [])][:12])
qp = [q for q in fm.get("quarantined_proteins") or [] if str(q.get("name")).startswith("BioX")]
print("quarantined_proteins BioX:", [(q.get("action"), q.get("process"), q.get("json_pointer"), q.get("reason"), q.get("pass")) for q in qp])
for m in merged["processes"]["reactions"]:
    for f in ("enzymes", "modifiers"):
        for a in m.get(f) or []:
            if isinstance(a, dict) and "biox" in norm(a.get("protein") or a.get("entity") or a.get("name")):
                print("merged:", m.get("name"), f, {k: a.get(k) for k in ("protein", "entity", "name", "provenance", "role")}, "evidence" in a)
rec = recover_for_output(fm, rd)
print("actors recovered:", [(a["step"], a["field"], a["actor"].get("entity")) for a in (rec.get("output_recovered") or {}).get("actors") or []])
print("mnp:", [(e["name"], e["reason"][:200]) for e in rec.get("mentioned_not_placed") or []][:4])
