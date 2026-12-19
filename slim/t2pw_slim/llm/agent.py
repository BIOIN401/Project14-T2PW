"""The search loop (ERRORS.md B5, job 26): the model looks at the pathway, decides what is missing and asks for searches.

Runs at the end of run.py stage_extract, after the paper extraction, the second look, the gap search and the database frame,
and before the lookups, so a step it adds gets ids, enzymes and checks like any other. Each turn the model answers one JSON
object: a tool call (llm/agent_tools.py: pubmed_search, read_paper, kegg, rhea, reactome) or {"done": true}, with the steps it
can source from the result it just saw. No native tool calling: the model is gemma on OpenRouter. At most SLIM_AGENT_CALLS tool
calls per pathway (0: none). Every call goes to <run>/agent.jsonl.

A step is checked in code (llm/agent_ground.py): a quote found in text a tool showed is `stated` and cites the paper, a tool-returned
database id is `filled`, anything else is `possible` (dashed, not in SBML). Nothing is dropped. Steps join the pathway through the
Merger, so a step the pathway already has gains evidence and is not added twice; an existing step keeps its status.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..build.merge import Merger, _add_ev, name_key
from ..build.name_join import pairs
from ..inputs.target import target_of
from ..model import Pathway
from .agent_ground import Verdict, ground
from .agent_tools import Out, Tools
from .client import LLMError
from .gap_papers import Doc, _adopt
from .schema import Step, fill, load_prompt, step_from
from .second_look import _name, gaps

MAX_BAD = 3        # replies that were no tool call and no "done" (the loop ends after this many)
MAX_LISTED = 40    # steps shown to the model
OLD_CHARS = 500    # an older tool result is shown this short (the latest ones in full)
KEEP_FULL = 2


def _line(pw: Pathway, r: Any) -> str:
    enz = ", ".join(p.name for e in r.enzymes if (p := pw.protein(e))) or "-"
    return (f"- {r.id}: " + " + ".join(_name(pw, p.ref) for p in r.inputs) + " -> " + " + ".join(_name(pw, p.ref) for p in r.outputs)
            + f" [{enz}] ({r.status})")


def _system(pw: Pathway, template: str, left: int) -> str:
    unmade, unused = gaps(pw)
    names = lambda ids: ", ".join(_name(pw, c) for c in ids[:12]) or "(none)"  # noqa: E731
    return fill(template, pathway=pw.name, organism=pw.organism or "an unknown organism", target=target_of(pw.name) or pw.name,
                steps="\n".join(_line(pw, r) for r in pw.reactions[:MAX_LISTED]) or "(no step yet)",
                unmade=names(unmade), unused=names(unused), left=left,
                papers="; ".join(f"{p.id} {p.title[:60]}" for p in pw.papers) or "(none)")


def _user(history: list[tuple[str, str]], got: list[str]) -> str:
    out = []
    for i, (call, text) in enumerate(history):
        out.append(f"CALL {i + 1}: {call}\nRESULT:\n" + (text if i >= len(history) - KEEP_FULL else text[:OLD_CHARS] + (" ..." if len(text) > OLD_CHARS else "")))
    if got:
        out.append("Steps you have already proposed (do not repeat them):\n" + "\n".join(got))
    return "\n\n".join(out) or "No tool call yet. Make the first one."


def _log(path: Path, rec: dict, settings: Any) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(settings.scrub(json.dumps(rec, ensure_ascii=False)) + "\n")


def run_agent(pw: Pathway, f: Any, llm: Any, settings: Any, run_dir: Path, papers: list, fresh: bool = False) -> dict:
    """Returns pw.run["agent"]: {calls, cap, turns, steps_proposed, stated, filled, possible, joined}."""
    cap = max(0, int(settings.agent_calls))
    st: dict = {"calls": 0, "cap": cap, "turns": 0, "steps_proposed": 0, "stated": 0, "filled": 0, "possible": 0, "joined": 0,
                "papers": {}}
    pw.run["agent"] = st
    if cap == 0:
        return st
    path = run_dir / "agent.jsonl"
    path.write_text("", encoding="utf-8")
    tools = Tools(pw, f, settings)
    version, template = load_prompt("agent")
    history: list[tuple[str, str]] = []
    items: list[tuple[Step, Verdict, str]] = []
    seen: set[str] = set()
    bad = 0
    while st["turns"] < cap + MAX_BAD + 2:
        st["turns"] += 1
        left = cap - st["calls"]
        try:
            rep = llm.ask_json(_system(pw, template, left), _user(history, [x[2] for x in items]), version, fresh=fresh)
        except LLMError as e:
            pw.note("pathway", "warn", f"Search loop: the LLM call failed, so the loop stopped: {e}")
            break
        data = rep.data if isinstance(rep.data, dict) else {}
        for raw in data.get("steps") or []:
            _take(pw, raw, tools, items, seen, st, path, settings)
        if data.get("done") or left <= 0:
            break
        name = str(data.get("tool") or "")
        if not name:
            bad += 1
            if bad >= MAX_BAD:
                break
            continue
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        st["calls"] += 1
        t0 = time.monotonic()
        try:
            out, err = tools.call(name, args), ""
        except Exception as e:  # noqa: BLE001 - a tool failure (ToolError, FetchError, a bad page) is one logged call, never a stop
            out, err = Out(""), f"{type(e).__name__}: {e}"
        _log(path, {"turn": st["turns"], "call": st["calls"], "tool": name, "args": args, "why": str(data.get("why") or "")[:200],
                    "ok": not err, "error": err[:300], "chars": len(out.text), "ids": out.ids, "ms": int((time.monotonic() - t0) * 1000)},
             settings)
        history.append((f"{name} {json.dumps(args, ensure_ascii=False)[:200]}", out.text or f"ERROR: {err}"))
    _apply(pw, items, tools, papers, run_dir, st)
    pw.note("pathway", "info", f"Search loop: {st['calls']} tool call(s) of {cap} allowed; {st['steps_proposed']} step(s) proposed: "
            f"{st['stated']} stated by a paper it read, {st['filled']} filled from a database result, {st['possible']} possible "
            f"(no tool result backs them: dashed, not in SBML); {st['joined']} already in the pathway and now cite the loop's source.")
    return st


def _take(pw: Pathway, raw: Any, tools: Tools, items: list, seen: set[str], st: dict, path: Path, settings: Any) -> None:
    """Parse one proposed step and check its source now, while everything shown so far is on record."""
    src = raw.get("source") if isinstance(raw, dict) else None
    src = src if isinstance(src, dict) else {}
    step, why = step_from({**raw, "kind": "reaction", "quote": src.get("quote") or ""} if isinstance(raw, dict) else raw)
    if step is None:
        pw.note("pathway", "info", f"Search loop: a proposed step could not be read and was not used: {why}")
        return
    key = " + ".join(sorted(name_key(p.name) for p in step.inputs)) + ">" + " + ".join(sorted(name_key(p.name) for p in step.outputs))
    if key in seen:
        return
    seen.add(key)
    v = ground(step, src, tools.shown, tools.lines)
    st["steps_proposed"] += 1
    st[v.status] += 1
    text = " + ".join(p.name for p in step.inputs) + " -> " + " + ".join(p.name for p in step.outputs)
    items.append((step, v, text))
    _log(path, {"turn": st["turns"], "step": text, "status": v.status, "source": src, "reasons": v.reasons}, settings)


def _apply(pw: Pathway, items: list, tools: Tools, papers: list, run_dir: Path, st: dict) -> None:
    """Merge the steps (as possible, so the Merger never promotes a step), then set each new step's status from its verdict."""
    if not items:
        return
    names = [p.name for s, _, _ in items for p in s.inputs + s.outputs]
    m = Merger(pw, [(a, b) for a, b, _ in pairs(names + [c.name for c in pw.compounds])])
    for c in pw.compounds:
        for s in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
    for step, v, text in items:
        step.certainty, step.paper = "possible", ""
        before, n_ev = len(pw.reactions), {r.id: len(r.evidence) for r in pw.reactions}
        m.add_step(step, v.evidence[0])
        new = pw.reactions[-1] if len(pw.reactions) > before else None
        r = new or next((x for x in pw.reactions if len(x.evidence) > n_ev.get(x.id, 0)), None)
        if r is None:
            continue
        for e in v.evidence[1:]:
            _add_ev(r.evidence, e)
        if new is not None:
            r.status = v.status
            pw.note(r.id, "info", "Search loop: " + {
                "stated": "a paper the loop read states this step (the quote is in the text a tool showed).",
                "filled": "a database result the loop got names this step (the id is in a tool result).",
                "possible": "the model proposed this step, but no tool result backs it (" + "; ".join(v.reasons or ["it calls it possible"])
                            + "), so it stays possible: dashed, not in SBML."}[v.status])
        else:
            st["joined"] += 1
            pw.note(r.id, "info", f"Search loop: the step was already there; the loop's {v.status} source ({text}) was added as evidence.")
        for e in v.evidence:
            pid = e.paper or ""
            if e.kind == "paper" and v.status == "stated" and pid not in {p.id for p in pw.papers} and pid.removeprefix("PMID:") in tools.fetched:
                _adopt(pw, Doc(pid, tools.fetched[pid.removeprefix("PMID:")], "species not stated", False), papers, run_dir, st,
                       found_by="agent")
