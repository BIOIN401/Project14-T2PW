"""Tables for the RESULT doc from rr/replay_r4, and what changed against replay (r3). usage: report_md2.py <out.md> <changes.json>"""
import json
import sys
from pathlib import Path

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
NEW = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr/replay_r4")
OLD = Path("C:/t/vis-runs/scratch/oq/OQ-40/replay")
outp, chg = Path(sys.argv[1]), Path(sys.argv[2])
L = []
tot = {"reactions": 0, "specific": 0, "generic": 0, "none": 0, "added_lines": 0, "compounds_added": 0, "compounds_reused": 0}
changes = []
reasons_all = {}
for slug, rel in RUNS.items():
    a = json.loads((NEW / slug / "payload_after.json").read_text(encoding="utf-8"))
    b = json.loads((LEGS / rel / "final_mapped.json").read_text(encoding="utf-8"))
    o = json.loads((OLD / slug / "payload_after.json").read_text(encoding="utf-8"))
    rep = json.loads((NEW / slug / "report.json").read_text(encoding="utf-8"))
    rxs_a, rxs_b, rxs_o = a["processes"]["reactions"], b["processes"]["reactions"], o["processes"]["reactions"]
    spec = [r for r in rxs_a if (r.get("completion") or {}).get("source") == "rhea"]
    gen = [r for r in rxs_a if (r.get("completion") or {}).get("source") == "rhea_generic"]
    none = [r for r in rxs_a if (r.get("completion") or {}).get("source") == "none"]
    L.append(f"### {slug}\n")
    reasons = {}
    for r in none:
        k = r["completion"]["reason"]
        reasons[k] = reasons.get(k, 0) + 1
        reasons_all[k] = reasons_all.get(k, 0) + 1
    L.append(f"Reactions {len(rxs_a)}; specific anchors {len(spec)}; generic anchors {len(gen)}; not anchored {len(none)} {json.dumps(reasons)}; "
             f"participants added to reactions {rep['participants_added']} (new compound rows {rep['compounds_added']}, existing rows reused {rep['compounds_reused']}); "
             f"model calls {rep['model_calls']}; Rhea/ChEBI requests {rep['net']['requests']}, cache hits {rep['net']['cache_hits']}.\n")
    tot["reactions"] += len(rxs_a); tot["specific"] += len(spec); tot["generic"] += len(gen); tot["none"] += len(none)
    tot["compounds_added"] += rep["compounds_added"]; tot["compounds_reused"] += rep["compounds_reused"]
    L.append("Added participants (one line each):\n")
    L.append("| # | reaction as the paper states it | added participant | side | ChEBI | coeff | Rhea | kind |")
    L.append("|---|---|---|---|---|---|---|---|")
    n = 0
    for rb, ra in zip(rxs_b, rxs_a):
        c = ra.get("completion") or {}
        if c.get("source") not in ("rhea", "rhea_generic"):
            continue
        stated = f"{rb.get('name')}: {' + '.join(rb.get('inputs') or [])} => {' + '.join(rb.get('outputs') or [])}"
        for p in c["participants"]:
            if p["added"]:
                n += 1
                L.append(f"| {n} | {stated} | {p['name']} | {p['side']} | {p['chebi_id']} | {p['coefficient']} | {c['rhea_id']} | {'generic' if c['source']=='rhea_generic' else 'specific'} |")
    if not n:
        L.append("| - | none added | | | | | | |")
    tot["added_lines"] += n
    L.append("")
    L.append("Per reaction:\n")
    L.append("| reaction (paper) | enzymes | outcome | detail |")
    L.append("|---|---|---|---|")
    for rb, ra, ro in zip(rxs_b, rxs_a, rxs_o):
        c = ra.get("completion") or {}
        co = ro.get("completion") or {}
        enz = ", ".join(e.get("entity", "") for e in ra.get("enzymes") or [])
        stated = f"{rb.get('name')}: {' + '.join(rb.get('inputs') or [])} => {' + '.join(rb.get('outputs') or [])}"
        if c.get("source") in ("rhea", "rhea_generic"):
            L.append(f"| {stated} | {enz} | {'specific' if c['source']=='rhea' else 'generic'} anchor {c['rhea_id']} via {c['via_query']} | {c['equation']} |")
        else:
            cand = "; ".join(f"{k['rhea_id']}" for k in c.get("candidates") or [])
            L.append(f"| {stated} | {enz} | not anchored: {c.get('reason')} | {c.get('detail')}{(' [candidates: ' + cand + ']') if cand else ''} |")
        if (c.get("source"), c.get("rhea_id"), c.get("reason")) != (co.get("source"), co.get("rhea_id"), co.get("reason")):
            changes.append({"pathway": slug, "reaction": stated, "before": [co.get("source"), co.get("rhea_id"), co.get("reason")],
                            "after": [c.get("source"), c.get("rhea_id"), c.get("reason")], "flags": [x.get("check") for x in rb.get("evidence_checks") or []]})
    L.append("")
L.append(f"TOTAL {json.dumps(tot)} reasons {json.dumps(reasons_all)}")
outp.write_text("\n".join(L), encoding="utf-8")
chg.write_text(json.dumps(changes, indent=1, ensure_ascii=False), encoding="utf-8")
print(L[-1])
for c in changes:
    print(c)
