"""Markdown tables for the RESULT doc from a replay dir. usage: report_md.py <replay-dir> <out.md>"""
import json
import sys
from pathlib import Path

base, outp = Path(sys.argv[1]), Path(sys.argv[2])
L = []
tot = {"reactions": 0, "specific": 0, "generic": 0, "none": 0, "added_lines": 0, "compounds_added": 0, "compounds_reused": 0}
for slug in ["biotin", "irinotecan", "urea_cycle", "artemisinin"]:
    d = base / slug
    if not (d / "payload_after.json").exists():
        continue
    a = json.loads((d / "payload_after.json").read_text(encoding="utf-8"))
    b = json.loads((d / "payload_before.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    rxs_a, rxs_b = a["processes"]["reactions"], b["processes"]["reactions"]
    spec = [r for r in rxs_a if (r.get("completion") or {}).get("source") == "rhea"]
    gen = [r for r in rxs_a if (r.get("completion") or {}).get("source") == "rhea_generic"]
    none = [r for r in rxs_a if (r.get("completion") or {}).get("source") == "none"]
    L.append(f"### {slug}\n")
    L.append(f"Reactions {len(rxs_a)}; specific anchors {len(spec)}; generic anchors {len(gen)}; not anchored {len(none)}; "
             f"participants added to reactions {rep['participants_added']} (new compound rows {rep['compounds_added']}, existing rows reused {rep['compounds_reused']}); "
             f"model calls {rep['model_calls']}; Rhea/ChEBI requests {rep['net']['requests']}, cache hits {rep['net']['cache_hits']}.\n")
    tot["reactions"] += len(rxs_a)
    tot["specific"] += len(spec)
    tot["generic"] += len(gen)
    tot["none"] += len(none)
    tot["compounds_added"] += rep["compounds_added"]
    tot["compounds_reused"] += rep["compounds_reused"]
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
    for rb, ra in zip(rxs_b, rxs_a):
        c = ra.get("completion") or {}
        enz = ", ".join(e.get("entity", "") for e in ra.get("enzymes") or [])
        stated = f"{rb.get('name')}: {' + '.join(rb.get('inputs') or [])} => {' + '.join(rb.get('outputs') or [])}"
        if c.get("source") in ("rhea", "rhea_generic"):
            L.append(f"| {stated} | {enz} | {'specific' if c['source']=='rhea' else 'generic'} anchor {c['rhea_id']} via {c['via_query']} | {c['equation']} |")
        else:
            cand = "; ".join(f"{k['rhea_id']}" for k in c.get("candidates") or [])
            L.append(f"| {stated} | {enz} | not anchored: {c.get('reason')} | {c.get('detail')}{(' [candidates: ' + cand + ']') if cand else ''} |")
    L.append("")
L.append(f"TOTAL {json.dumps(tot)}")
outp.write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[-1:]))
