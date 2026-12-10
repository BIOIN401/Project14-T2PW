"""Print, per pathway, every reaction before/after and the completion summary. usage: show.py <replay-dir-name> [slug...]"""
import json
import sys
from pathlib import Path

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("C:/t/vis-runs/scratch/oq/OQ-40/replay")
slugs = sys.argv[2:] or ["biotin", "irinotecan", "urea_cycle", "artemisinin"]
out = []
for slug in slugs:
    d = base / slug
    if not (d / "payload_after.json").exists():
        continue
    a = json.loads((d / "payload_after.json").read_text(encoding="utf-8"))
    b = json.loads((d / "payload_before.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    out.append(f"===== {slug}: " + json.dumps({k: v for k, v in rep.items() if k not in ("details", "net")}))
    out.append("  net " + json.dumps(rep.get("net")))
    for rb, ra in zip(b["processes"]["reactions"], a["processes"]["reactions"]):
        c = ra.get("completion") or {}
        out.append(f" RX {ra.get('name')!r} [{ra.get('biological_state')}] enz={[e.get('entity') for e in ra.get('enzymes') or []]}")
        out.append(f"    before: {rb.get('inputs')} => {rb.get('outputs')}")
        if ra.get("inputs") != rb.get("inputs") or ra.get("outputs") != rb.get("outputs"):
            out.append(f"    after : {ra.get('inputs')} => {ra.get('outputs')}")
        out.append(f"    completion.source={c.get('source')}")
        if c.get("source") in ("rhea", "rhea_generic"):
            out.append(f"      {c['rhea_id']} ec={c.get('ec')} via={c.get('via_query')} orient={c.get('orientation')} by={c.get('chosen_by')} balance={c.get('balance')}")
            out.append(f"      eq: {c['equation']}")
            for p in c["participants"]:
                out.append(f"        {p['side']:6} {p['coefficient']} x {p['name']} {p['chebi_id'] or p['rhea_component']} stated={p['stated_by_paper']} added={p['added']} placeholder={p['placeholder']} match={p['matched_by']} payload={p['payload_name']}")
            if c.get("paper_only"):
                out.append(f"      paper_only: {c['paper_only']}")
            if c.get("placeholders_not_added"):
                out.append(f"      placeholders_not_added: {c['placeholders_not_added']}")
        elif c:
            out.append(f"      reason={c.get('reason')} :: {c.get('detail')}")
            for k in c.get("candidates") or []:
                out.append(f"        cand {k['rhea_id']} via {k['via']}: {k['equation']}")
print("\n".join(out))
