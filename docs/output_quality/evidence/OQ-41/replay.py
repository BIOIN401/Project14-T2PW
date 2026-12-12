"""OQ-41 evidence: replay consolidate_reactions on the four study runs' final_mapped.json (offline, read-only Rhea cache, no network, no LLM).

usage: oq41_replay.py <mode: anchored|plain> <outdir> [slug ...]
  anchored: the OQ-40 stage runs first (T2PW_RHEA_ANCHORING=1, the kit's warm cache), then the consolidation. plain: the consolidation alone.
Writes to <outdir>: <slug>.report.json (the stage report), <slug>.steps.txt (reference steps, steps before, steps after, transports, every
removed / merged row with its whole original row), summary.json. The payloads themselves are not written (large; rerun this script).
"""
import copy
import json
import os
import socket
import sys
from pathlib import Path

mode, outdir = sys.argv[1], Path(sys.argv[2])
only = sys.argv[3:]
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_CONSOLIDATION"] = "1"
os.environ["T2PW_RHEA_ANCHORING"] = "1" if mode == "anchored" else "0"
sys.stdout.reconfigure(encoding="utf-8")


def _no_net(*a, **k):
    raise RuntimeError("NETWORK USED")


socket.socket.connect = _no_net
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402
from t2pw.service import final_payload_stages as ST  # noqa: E402

TREE = Path(os.environ.get("OQ41_TREE", "C:/t/oq/OQ-41"))
LEGS = Path("C:/t/vis-runs/new1203-out/legs")
CACHE = "C:/t/vis-runs/oqkit/rhea_cache"
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}


class ROCache(Cache):
    puts = 0

    def put(self, *a, **k):
        ROCache.puts += 1


def en(a):
    return (a.get("entity") or a.get("name")) if isinstance(a, dict) else a


def line(r):
    c = r.get("completion") or {}
    fl = [f.get("flag") for f in r.get("flags") or []]
    return (f"  {str(r.get('name'))[:58]!r:60} st={r.get('biological_state')!r:34} in={r.get('inputs')} out={r.get('outputs')} enz={[en(a) for a in r.get('enzymes') or []]}"
            f" dir={r.get('direction')} rev={r.get('reversible')} anchor={c.get('rhea_id')} flags={fl}")


outdir.mkdir(parents=True, exist_ok=True)
summary = {}
for slug, rel in RUNS.items():
    if only and slug not in only:
        continue
    ref = json.loads((TREE / "docs/output_quality/reference" / f"{slug}.json").read_text(encoding="utf-8"))
    p = json.loads((LEGS / rel / "final_mapped.json").read_text(encoding="utf-8"))
    paper = (LEGS / rel.rsplit("/strict", 1)[0] / "01_source_text.txt").read_text(encoding="utf-8")
    ctx = {"fetcher": None, "cache": ROCache(CACHE), "today": "2026-12-01", "paper_text": paper, "chat_fn": None, "offline": True, "state": {}, "organism": ""}
    before = copy.deepcopy(p)
    if mode == "anchored":
        R.anchor_reactions(p, ctx)
    anchored = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx)
    again = copy.deepcopy(p)
    rep2 = R.consolidate_reactions(again, ctx)
    out = []
    out.append(f"### {slug} ({mode}): reactions {len(before['processes']['reactions'])} -> {len(p['processes']['reactions'])}, transports "
               f"{len(before['processes'].get('transports') or [])} -> {len(p['processes'].get('transports') or [])}; error={rep.get('error')}")
    out.append("-- REFERENCE steps (docs/output_quality/reference)")
    for s in ref["steps"]:
        st = s.get("stated", {})
        out.append(f"  {s['id']:5} {str(s.get('kind')):9} in={st.get('in')} out={st.get('out')} enz={st.get('enzymes')} tr={st.get('transporters')} place={st.get('place')} rev={st.get('reversible')} tier={s.get('tier')}")
    out.append(f"-- BEFORE ({len(before['processes']['reactions'])})")
    out += [line(r) for r in before["processes"]["reactions"]]
    out.append(f"-- AFTER ({len(p['processes']['reactions'])})")
    out += [line(r) for r in p["processes"]["reactions"]]
    out.append("-- TRANSPORTS before")
    out += [f"  {t.get('name')} | {t.get('cargo')} | {t.get('from_biological_state')} -> {t.get('to_biological_state')} | {[en(x) for x in t.get('transporters') or []]}" for t in before["processes"].get("transports") or []]
    out.append("-- TRANSPORTS after")
    out += [f"  {t.get('name')} | {t.get('cargo')} | {t.get('from_biological_state')} -> {t.get('to_biological_state')} | {[en(x) for x in t.get('transporters') or []]}" for t in p["processes"].get("transports") or []]
    out.append("-- EVERY MERGED AND REMOVED ROW (row = index in the list before; the original row as it was)")
    for k in ("merged", "removed"):
        for e in rep.get(k) or []:
            rec = next((q for q in p.get("quarantined_locked_reactions") or [] if q.get("consolidation") and q.get("reaction_name") == e["reaction"]
                        and q.get("json_pointer") == f"/processes/reactions/{e['row']}"), None)
            o = (rec or {}).get("original_reaction") or {}
            out.append(f"  [{k.upper()}] item {e['item']} R{e['row']} {e['reaction']!r} (state {e.get('biological_state')!r}) -> {e.get('into')!r}\n"
                       f"      reason={e['reason']} | why: {e['why']}\n"
                       f"      original: in={o.get('inputs')} out={o.get('outputs')} enz={[en(a) for a in o.get('enzymes') or []]} lock={e.get('lock')}\n"
                       f"      quote: {e['quote']!r}" + (f"\n      reversible_basis: {e['reversible_basis']}" if e.get("reversible_basis") else ""))
    for e in rep.get("flagged") or []:
        out.append(f"  [FLAGGED, kept] {json.dumps(e, ensure_ascii=False)}")
    for e in rep.get("participants_flagged") or []:
        out.append(f"  [PARTICIPANT -> flags] {json.dumps(e, ensure_ascii=False)}")
    for k, v in (rep.get("enzymes") or {}).items():
        for e in v:
            out.append(f"  [ENZYMES {k}] {json.dumps(e, ensure_ascii=False)}")
    for e in rep.get("transports_merged") or []:
        out.append(f"  [TRANSPORT merged] {e['transport']!r} -> {e['into']!r} | {e['cargo']} {e['from']} -> {e['to']} | quote {e['quote'][:100]!r}")
    for e in rep.get("pending_state_merge") or []:
        out.append(f"  [PENDING, survives only until the state merge (OQ-50)] {e['a']!r} | {e['b']!r} | {e['state_a']} / {e['state_b']}")
    idem = again == p
    out.append(f"-- idempotent: {idem}; second run merged/removed: {len(rep2.get('merged') or [])}/{len(rep2.get('removed') or [])}; "
               f"non_idempotent_stages(list, on the anchored payload): {ST.non_idempotent_stages(copy.deepcopy(anchored), ctx)}")
    (outdir / f"{slug}.steps.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (outdir / f"{slug}.report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    summary[slug] = {"reactions_before": len(before["processes"]["reactions"]), "reactions_after": len(p["processes"]["reactions"]),
                     "transports_before": len(before["processes"].get("transports") or []), "transports_after": len(p["processes"].get("transports") or []),
                     "merged": len(rep.get("merged") or []), "removed": len(rep.get("removed") or []), "flagged": len(rep.get("flagged") or []),
                     "participants_flagged": len(rep.get("participants_flagged") or []),
                     "enzymes": {k: len(v) for k, v in (rep.get("enzymes") or {}).items()}, "transports_merged": len(rep.get("transports_merged") or []),
                     "pending": len(rep.get("pending_state_merge") or []), "idempotent": idem, "error": rep.get("error")}
    print("==", slug, json.dumps(summary[slug], ensure_ascii=False))
(outdir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print("cache puts", ROCache.puts)
