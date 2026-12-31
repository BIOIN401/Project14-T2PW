"""received.json (job 404): one file per run that says what the run received, what it used, and what it did not try.

Rows are {what, source, id, used, why}. No paper text, quote or query string is written: a url is cut to host and
path. A reason comes from what the code already recorded; when it did not record one the row says "not recorded"."""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

from ..model import Pathway

SEARCH_OPS = {"find", "link", "list", "search", "query", "conv"}  # a path like these asks a question, it names no record
TAIL_EXT = re.compile(r"\.(json|txt|xml|tsv|fasta|rdf)$")
NOT_RECORDED = "not recorded"
MAX_IDS = 50


def _row(what: str, source: str, ident: str, used: bool, why: str) -> dict[str, Any]:
    return {"what": what, "source": source, "id": ident, "used": used, "why": why}


def _tokens(pw: Pathway) -> set[str]:
    """Every word of the pathway's elements (evidence, id fields, reactions): the ids it stands on."""
    blob = json.dumps([dataclasses.asdict(x) for x in pw.compounds + pw.proteins + pw.reactions + pw.transports], default=str)
    return set(re.findall(r"[A-Za-z0-9]+", blob))


def _taken(ident: str, toks: set[str]) -> bool:
    last = (re.findall(r"[A-Za-z0-9]+", ident) or [""])[-1]
    return len(last) >= 4 and last in toks  # a shorter tail would match any number in the file


def paper_rows(pw: Pathway, search: dict) -> list[dict]:
    steps = pw.reactions + pw.transports
    rows, have = [], {p.id for p in pw.papers}
    for p in pw.papers:
        cites = [s for s in steps if any(e.kind == "paper" and e.paper == p.id for e in s.evidence)]
        how = {"abstract_only": "read as its abstract only: no free full text"}.get(p.text_source or "", f"read ({p.text_source or 'no text'})")
        rows.append(_row("paper", p.found_by or NOT_RECORDED, p.id, p.chars > 0,
                         (how if p.chars > 0 else "no text could be read") +
                         f"; {len(cites)} step(s) cite it, {sum(s.status != 'possible' for s in cites)} of them solid"))
    kept = set(search.get("kept") or [])
    for c in search.get("candidates") or []:
        if f"PMID:{c.get('pmid')}" in have:
            continue
        if c.get("states_steps") is None:
            why = "not judged: over the cap of papers judged"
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


def record_rows(log: list, toks: set[str]) -> list[dict]:
    """One row per (source, id); a search (a question, no one record) is one row per source with its count."""
    seen: dict[tuple[str, str], list] = {}
    for host, path, searched, out in log:
        tail = TAIL_EXT.sub("", path.rstrip("/").rsplit("/", 1)[-1])
        if searched or SEARCH_OPS & set(path.split("/")):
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
        what = f"repeat of call {r.get('of_call')}, answered from memory" if r.get("repeat") else f"call {r.get('call')}"
        why = what + ("" if r.get("repeat") else f"; {len(ids)} id(s) returned, {len(free)} taken by no step" + (
            ": " + " ".join(free[:MAX_IDS]) + (f" (+{len(free) - MAX_IDS} more)" if len(free) > MAX_IDS else "") if free else "")
            + (f"; failed: {str(r.get('error'))[:100]}" if r.get("error") else ""))
        rows.append(_row("search call", r["tool"], str(r.get("call") or f"repeat of {r.get('of_call')}"), len(ids) > len(free), why))
    return rows


def not_tried(pw: Pathway, agent: list[dict], search: dict, f: Any, settings: Any) -> list[dict]:
    out = []
    if not getattr(settings, "core_api_key", ""):
        out.append(_row("not tried", "CORE", "", False, "no CORE key is set"))
    inner = getattr(f, "inner", None)
    for host, (why, _status) in sorted((getattr(inner, "given_up", None) or {}).items()):
        out.append(_row("not tried", host, "", False, why))
    for name in sorted(getattr(inner, "missed", None) or ()):
        out.append(_row("not tried", name, "", False, "did not answer at least once"))
    st = pw.run.get("agent") or {}
    if st.get("cap") is not None and st["cap"] > st.get("calls", 0):
        stop = next((r["error"] for r in reversed(agent) if r.get("error")), "the model said it was done")
        out.append(_row("not tried", "search loop", "", False, f"{st['cap'] - st.get('calls', 0)} of {st['cap']} calls left; the loop stopped: {str(stop)[:100]}"))
    out += [_row("not tried", "paper search", "", False, str(x)[:200]) for x in search.get("reasons") or []]
    return out


def build(pw: Pathway, search: dict, agent: list[dict], log: list, f: Any = None, settings: Any = None) -> dict:
    toks = _tokens(pw)
    rows = paper_rows(pw, search) + record_rows(log, toks) + step_rows(pw) + call_rows(agent, toks)
    skipped = not_tried(pw, agent, search, f, settings)
    n = lambda w, **k: sum(r["what"] == w and all(r[a] == b for a, b in k.items()) for r in rows)  # noqa: E731
    calls = [r for r in rows if r["what"] == "search call"]
    counts = {"papers": n("paper"), "papers_read": n("paper", used=True), "records": n("record"), "records_used": n("record", used=True),
              "model_steps_dropped": n("model step"), "search_calls": len(calls), "search_calls_repeated": sum(r["id"].startswith("repeat") for r in calls),
              "ids_taken_by_no_step": sum(not _taken(str(x), toks) for r in agent if "tool" in r for x in r.get("ids") or []),
              "not_tried": len(skipped), "requests_asked": len(log),
              "fetcher_requests": getattr(f, "requests", 0) + getattr(f, "hits", 0)}
    return {"counts": counts, "rows": rows, "not_tried": skipped}


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(pw: Pathway, run_dir: Path, f: Any, settings: Any) -> dict:
    """Written once at the end, for a failed run too. Returns the counts block (summary.json gets only that)."""
    agent = []
    for line in (run_dir / "agent.jsonl").read_text(encoding="utf-8").splitlines() if (run_dir / "agent.jsonl").exists() else []:
        try:  # one broken line costs that line
            agent.append(json.loads(line))
        except ValueError:
            pass
    got = build(pw, _json(run_dir / "search.json"), agent, list(getattr(f, "log", None) or []), f, settings)
    (run_dir / "received.json").write_text(settings.scrub(json.dumps(got, indent=1, ensure_ascii=False)), encoding="utf-8")
    return got["counts"]
