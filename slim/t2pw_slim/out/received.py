"""received.json (job 404): what a run received, used and did not try. Rows {what, source, id, used, why}; no paper text, quote
or query string (a url is cut to host and path); a reason the run did not record is "not recorded"."""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

from ..inputs import check
from ..inputs.search import MAX_JUDGED
from ..model import Pathway

SEARCH_OPS = {"find", "link", "list", "search", "query", "conv"}  # a path like these asks a question, it names no record
TAIL_EXT = re.compile(r"\.(json|txt|xml|tsv|fasta|rdf)$")
NOT_RECORDED = "not recorded"
JUDGE_WHY = ("no abstract to judge", "no readable reply")  # the reasons search.py sets itself


def _row(what: str, source: str, ident: str, used: bool, why: str) -> dict[str, Any]:
    return {"what": what, "source": source, "id": ident, "used": used, "why": why}


def _cut(text: Any) -> str:  # every url cut to its host: a url may carry a query
    return re.sub(r"https?://([^/\s]+)\S*", r"\1", str(text))


def _tokens(pw: Pathway) -> set[str]:
    items = [{k: v for k, v in dataclasses.asdict(x).items() if k != "taxon"} for x in pw.compounds + pw.proteins + pw.reactions + pw.transports]
    text = json.dumps(items, default=str) + " ".join(f"{p.id} {p.doi} {p.pmcid}" for p in pw.papers)  # not the taxon field
    return {w.strip(".") for w in re.findall(r"[A-Za-z0-9.]+", text)}


def _taken(ident: str, toks: set[str]) -> bool:
    last = ident.rsplit(":", 1)[-1].strip(".")
    return len(last) >= 4 and last in toks  # a shorter id would match any number in the file


def paper_rows(pw: Pathway, search: dict) -> list[dict]:
    steps = pw.reactions + pw.transports
    rows, have = [], {p.id for p in pw.papers}
    for p in pw.papers:
        cites = [s for s in steps if any(e.kind == "paper" and e.paper == p.id for e in s.evidence)]
        how = {"abstract_only": "read as its abstract only: no free full text"}.get(p.text_source or "", f"read ({p.text_source or 'no text'})")
        rows.append(_row("paper", p.found_by or NOT_RECORDED, p.id, p.chars > 0, (how if p.chars > 0 else "no text could be read") +
                         f"; {len(cites)} step(s) cite it, {sum(s.status != 'possible' for s in cites)} of them solid"))
    kept = set(search.get("kept") or [])
    for i, c in enumerate(search.get("candidates") or []):
        if f"PMID:{c.get('pmid')}" in have:
            continue
        if c.get("why") in JUDGE_WHY:
            why = c["why"]
        elif c.get("states_steps") is None:
            why = "not judged: over the cap of papers judged" if i >= MAX_JUDGED else f"not judged: {NOT_RECORDED}"
        elif not c["states_steps"]:
            why = "relevance no"
        elif (c.get("organism_score") or 0) <= 0:
            why = "relevance yes, but it studies another organism"
        elif c.get("pmid") in kept:
            why = "kept, but no record that it was read"
        else:
            why = f"over the limit: only {len(kept)} paper(s) are kept"
        rows.append(_row("paper", "search", f"PMID:{c.get('pmid')}", False, why))
    return rows


def check_rows(search: dict) -> list[dict]:
    """Job 412 (inputs/check.py): every full text fetched to score papers, every score, and the fetches the cap left out."""
    info = search.get("check") or {}
    cand = {c.get("pmid"): c for c in search.get("candidates") or []}
    kept = set(search.get("kept") or [])
    rows = []
    for x in info.get("fetched") or []:
        c = cand.get(x["pmid"]) or {}
        what = f"{x['source']}" if x["full_text"] else f"no full text ({x.get('why') or 'abstract only'})"
        rows.append(_row("paper check", "full text", f"PMID:{x['pmid']}", x["full_text"] and x["pmid"] in kept,
                         f"{what}; plain score {c.get('plain', 0)}, checked score {c.get('checked', 0)}"
                         f" (steps {' '.join(sorted({a['rid'] for a in c.get('accepted') or []})) or 'none'}); "
                         + ("kept" if x["pmid"] in kept else "not kept")))
    rows += [_row("paper check", "full text", f"PMID:{p}", False, f"not fetched: over the cap of {check.FETCH_CAP} full texts") for p in info.get("not_fetched") or []]
    rows += [_row("paper check", "model", f"PMID:{x['pmid']}", False, f"check failed, not 'checked 0': {x['why']}") for x in info.get("check_failed") or []]
    if "extra_judged" in info:
        rows.append(_row("paper check", "relevance", "", False, f"{info['extra_judged']} more paper(s) judged beyond the cap; "
                         f"{len(info.get('body_search_failed') or [])} full-text step search(es) failed"))
    return rows


def record_rows(log: list, toks: set[str]) -> list[dict]:
    """One row per (source, id); a search (a question, no one record) is one row per source with its count."""
    seen: dict[tuple[str, str], list] = {}
    for host, path, searched, out in log:
        parts = path.rstrip("/").split("/")
        tail = TAIL_EXT.sub("", parts[-2] if parts[-1].lower() == "kgml" and len(parts) > 1 else parts[-1])  # a map's file is named by the map
        if searched or SEARCH_OPS & set(parts) or tail.lower() == "json":  # a name looked up as .../JSON is a question too
            seen.setdefault((host, ""), []).append(out)
        else:
            for ident in [x for x in re.split(r"[+,]", tail) if x] or [""]:
                seen.setdefault((host, ident[:120]), []).append(out)
    rows = []
    for (host, ident), outs in sorted(seen.items()):
        got = "answered" if "answered" in outs else "none" if "none" in outs else "down"
        if not ident:
            rows.append(_row("record", host, "(search)", False, f"a search, asked {len(outs)} time(s); which record it fed is {NOT_RECORDED}"))
        elif got == "answered":
            ok = _taken(ident, toks)
            rows.append(_row("record", host, ident, ok, "its id stands in the pathway" if ok else "answered, nothing took it"))
        else:
            rows.append(_row("record", host, ident, False, "no answer" if got == "none" else "refused or down"))
    return rows


def step_rows(pw: Pathway) -> list[dict]:
    mark = "one step was dropped because it was malformed: "
    return [_row("model step", n.text.partition(mark)[0].strip(": ") or NOT_RECORDED, "", False, n.text.partition(mark)[2].split(":")[0][:100])
            for n in pw.notes if mark in n.text]


def call_rows(agent: list[dict], toks: set[str]) -> list[dict]:
    rows = []
    for r in agent:
        if "tool" not in r:
            continue
        ids = [str(x) for x in r.get("ids") or []]
        free = [x for x in ids if not _taken(x, toks)]
        tag = r.get("loop", "") + ("repeat of " if r.get("repeat") else "") + f"call {r.get('of_call') if r.get('repeat') else r.get('call')}"
        why = tag + (", answered from memory" if r.get("repeat") else f"; {len(ids)} id(s) returned, {len(free)} taken by no step" + (
            ": " + " ".join(free) if free else "") + (f"; failed: {_cut(r.get('error'))[:100]}" if r.get("error") else ""))
        rows.append(_row("search call", r["tool"], tag, len(ids) > len(free), why))
    return rows


def not_tried(pw: Pathway, search: dict, f: Any, settings: Any) -> list[dict]:
    out = []
    if not getattr(settings, "core_api_key", ""):
        out.append(_row("not tried", "CORE", "", False, "no CORE key is set"))
    for host, (why, _status) in sorted((getattr(getattr(f, "inner", None), "given_up", None) or {}).items()):
        out.append(_row("not tried", host, "", False, why))
    st = pw.run.get("agent") or {}
    if st.get("cap") is not None and st["cap"] > st.get("calls", 0):  # the loop's own note says why it stopped; a "done" leaves none
        stop = next((n.text.partition("Search loop: ")[2] for n in pw.notes if n.text.startswith("Search loop: stopped")), NOT_RECORDED)
        out.append(_row("not tried", "search loop", "", False, f"{st['cap'] - st.get('calls', 0)} of {st['cap']} calls left; {_cut(stop)[:120]}"))
    return out + [_row("not tried", "paper search", "", False, _cut(x)[:200]) for x in search.get("reasons") or []]


def build(pw: Pathway, search: dict, agent: list[dict], log: list, f: Any = None, settings: Any = None) -> dict:
    toks = _tokens(pw)
    calls = call_rows(agent, toks)
    rows = paper_rows(pw, search) + check_rows(search) + record_rows(log, toks) + step_rows(pw) + calls
    skipped = not_tried(pw, search, f, settings)
    n = lambda w, **k: sum(r["what"] == w and all(r[a] == b for a, b in k.items()) for r in rows)  # noqa: E731
    counts = {"papers": n("paper"), "papers_read": n("paper", used=True), "records": n("record"), "records_used": n("record", used=True),
              "model_steps_dropped": n("model step"), "search_calls": len(calls), "search_calls_repeated": sum("repeat of" in r["id"] for r in calls),
              "ids_taken_by_no_step": sum(not _taken(str(x), toks) for r in agent if "tool" in r for x in r.get("ids") or []),
              "not_tried": len(skipped), "requests_asked": len(log), "fetcher_requests": getattr(f, "requests", 0) + getattr(f, "hits", 0)}
    return {"counts": counts, "rows": rows, "not_tried": skipped}


def _lines(path: Path, loop: str = "") -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            out.append({**json.loads(line), "loop": loop})
        except ValueError:
            pass
    return out


def write(pw: Pathway, run_dir: Path, f: Any, settings: Any) -> dict:
    try:
        search = json.loads((run_dir / "search.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        search = {}
    agent = _lines(run_dir / "agent.jsonl") + _lines(run_dir / "nopaper" / "agent.jsonl", "nopaper ")
    got = build(pw, search, agent, list(getattr(f, "log", None) or []), f, settings)
    (run_dir / "received.json").write_text(settings.scrub(json.dumps(got, indent=1, ensure_ascii=False)), encoding="utf-8")
    return got["counts"]
