"""The search loop (ERRORS.md B5, job 26): the model looks at the pathway, decides what is missing and asks for searches.

Runs at the end of run.py stage_extract, after the paper extraction, the second look, the gap search and the database frame,
and before the lookups, so a step it adds gets ids, enzymes and checks like any other. Each turn the model answers one JSON
object: a tool call (llm/agent_tools.py: pubmed_search, read_paper, kegg, rhea, reactome) or {"done": true}, with the steps it
can source from the result it just saw. No native tool calling: the model is gemma on OpenRouter. At most SLIM_AGENT_CALLS tool
calls per pathway (run.py does not call the loop when it is 0) and at most WALL seconds. It also ends after MAX_DRY searches that
add nothing (_counts says which count) or MAX_AGAIN repeated calls in a row. Every call goes to <run>/agent.jsonl.

A step is checked in code (llm/agent_ground.py): a quote found in text a tool showed is `stated` and cites the paper, a tool-returned
database id is `filled`, anything else is `possible` (dashed, not in SBML). Nothing is dropped. Steps join the pathway through the
Merger, so a step the pathway already has gains evidence and is not added twice; an existing step keeps its status.

Job 87: steps join after each reply, so the model sees one working pathway, also written to <run>/pathway.json. The pathway is
rebuilt each time from the one the loop found plus every step proposed so far, so a later, better source just raises its step.

Job 165: with a paper and no database step the loop then runs once more with neither (llm/agent_free.py), and those steps join too.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Callable

from ..build.merge import Merger, _add_ev, name_key
from ..build.name_join import pairs
from ..build.scope import GO, LOOP, mark, restore
from ..inputs.target import target_of
from ..lookup.http import FetchError
from ..model import Evidence, Pathway
from ..run import _scrub
from .agent_free import blank, joined, search_alone, wanted
from .agent_ground import Verdict, copy_of_solid, ground, split_amounts, take_ec
from .agent_loose import offer
from .agent_memory import Memory, is_empty, key_of
from .agent_pick import pick_up
from .agent_tools import Out, Tools
from .client import LLMError
from .gap_papers import Doc, _adopt
from .schema import Step, fill, load_prompt, step_from
from .second_look import _name, gaps

MAX_BAD = 3        # replies that were no tool call and no "done" (the loop ends after this many)
MAX_LISTED = 40    # the newest steps the model is shown; older ones are shown too unless they are only possible
OLD_CHARS = 500    # an older tool result is shown this short (the latest ones in full)
KEEP_FULL = 2
WALL = 1200.0    # seconds of wall clock for the whole loop, checked each turn: 40 calls are about 55 turns, a slow live turn 16 s
MAX_AGAIN = 4    # repeated calls in a row (answered from memory) before the loop ends
MAX_DRY = 6      # counted searches in a row that add no step and raise no status before the loop ends
RANK = {"possible": 0, "filled": 1, "stated": 2}


def _line(pw: Pathway, r: Any) -> str:
    enz = ", ".join(p.name for e in r.enzymes if (p := pw.protein(e))) or "-"
    return (f"- {r.id}: " + " + ".join(_name(pw, p.ref) for p in r.inputs) + " -> " + " + ".join(_name(pw, p.ref) for p in r.outputs)
            + f" [{enz}] ({r.status})")


def _steps(pw: Pathway) -> str:
    old = len(pw.reactions) - MAX_LISTED
    lines = [_line(pw, r) for i, r in enumerate(pw.reactions) if i >= old or r.status != "possible"]
    if hidden := len(pw.reactions) - len(lines):
        lines.append(f"({hidden} older possible step(s) not shown)")
    return "\n".join(lines) or "(no step yet)"


def _system(pw: Pathway, template: str, left: int) -> str:
    unmade, unused = gaps(pw)
    names = lambda ids: ", ".join(_name(pw, c) for c in ids[:12]) or "(none)"  # noqa: E731
    return fill(template, pathway=pw.name, organism=pw.organism or "an unknown organism", target=target_of(pw.name) or pw.name,
                steps=_steps(pw),
                unmade=names(unmade), unused=names(unused), left=left,
                papers="; ".join(f"{p.id} {p.title[:60]}" for p in pw.papers) or "(none)")


def _user(history: list[tuple[str, str]]) -> str:
    out = []
    for i, (call, text) in enumerate(history):
        out.append(f"CALL {i + 1}: {call}\nRESULT:\n" + (text if i >= len(history) - KEEP_FULL else text[:OLD_CHARS] + (" ..." if len(text) > OLD_CHARS else "")))
    return "\n\n".join(out) or "No tool call yet. Make the first one."


def _log(path: Path, rec: dict, settings: Any) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(settings.scrub(json.dumps(rec, ensure_ascii=False)) + "\n")


def run_agent(pw: Pathway, f: Any, llm: Any, settings: Any, run_dir: Path, papers: list, fresh: bool = False) -> dict:
    """Returns pw.run["agent"]: {calls, cap, turns, steps_proposed, stated, filled, possible, joined, demoted_*}."""
    cap = settings.agent_calls
    st: dict = {"calls": 0, "cap": cap, "turns": 0, "steps_proposed": 0, "stated": 0, "filled": 0, "possible": 0, "joined": 0,
                "skipped": 0, "repeats": 0, "empty": 0, "picked": 0, "demoted_organism": 0, "demoted_currency": 0, "demoted_table": 0, "papers": {}}
    pw.run["agent"] = st
    path = run_dir / "agent.jsonl"
    path.write_text("", encoding="utf-8")
    tools = Tools(pw, f, settings)
    items: list[tuple[Step, Verdict, str]] = []
    offered: set[str] = set()  # job 152: ids the code showed the model unasked
    base = copy.deepcopy(pw)  # the pathway as the loop found it; the loop's own notes go here
    alone = (blank(pw), copy.deepcopy(st)) if wanted(pw, papers) else None  # job 165, asked before the loop adds to both
    merge = lambda: _merge(pw, base, items, tools, papers, run_dir, st, settings)  # noqa: E731
    try:
        _loop(pw, base, llm, settings, tools, path, st, items, merge, fresh, time.monotonic(), offered)
    finally:  # whatever the loop did, the steps it proposed are merged and the note says so
        try:
            try:  # job 40: reactions a tool reply listed that the model never wrote down join as possible steps. At the end only, when
                got = pick_up(base, tools.seen, items, offered)  # "never proposed" is known; against the compounds the loop found, not its own
                items.extend(got)
                st["picked"] = len(got)
            except Exception as e:  # noqa: BLE001 - the pick-up is a bonus; the model's own steps are merged whatever happens
                base.note("pathway", "warn", f"Search loop: reactions the tools listed could not be picked up ({type(e).__name__}: {e}).")
            if alone:  # job 165: the loop without the paper, after the run's own calls are over
                solid = any(r.status != "possible" or r.scoped for r in pw.reactions)
                items[:] = joined(items, search_alone(*alone, st, base, tools, f, llm, settings, run_dir, fresh, solid))
            merge()
            restore(pw)  # the lookups and database checks must see each step's own status; run.py judges again after them
        finally:
            for n in base.notes:  # a merge that raised must not lose the loop's notes (run.py reads "LLM call failed")
                pw.note(n.about, n.level, n.text)
            pw.note("pathway", "info", f"Search loop: {st['calls']} tool call(s) of {cap} allowed; {st['steps_proposed']} step(s) proposed: "
                    f"{st['stated']} stated by a paper it read, {st['filled']} filled from a database result, {st['possible']} possible "
                    f"(no tool result backs them: dashed, not in SBML); {st['joined']} already in the pathway and now cite the loop's source; "
                    f"demoted to possible or lower by the table, currency and organism checks: {st['demoted_table']}, "
                    f"{st['demoted_currency']}, {st['demoted_organism']}. {st['repeats']} call(s) repeated an earlier one and were answered from memory, "
                    f"{st['empty']} live call(s) came back empty, {st['picked']} listed reaction(s) the model never proposed were added as possible."
                    + ("" if "links" in pw.run or not st["steps_proposed"] else " No reply named a link for a step, so the link rule did not run."))
            _save(pw, base, run_dir, settings)
    return st


def _tally(pw: Pathway) -> tuple[int, int]:
    return len(pw.reactions), sum(RANK[r.status] for r in pw.reactions)


def _counts(out: Out, err: str, listed: set[str]) -> bool:
    """Whether a live search counts toward MAX_DRY. A tool error does not. A finder (Out.finder: it lists where to look, so it
    cannot give a step by itself) that listed something new does not; one that came back with nothing new does."""
    if not out.finder:
        return not err
    new = set(out.ids) - listed
    listed.update(new)
    return not new


def _loop(pw: Pathway, base: Pathway, llm: Any, settings: Any, tools: Tools, path: Path, st: dict, items: list,
          merge: Callable[[], None], fresh: bool, t0: float, offered: set[str]) -> None:
    version, template = load_prompt("agent")
    history: list[tuple[str, str]] = []
    keys: dict[str, int] = {}
    cap, bad, again, dry, searched, mem = st["cap"], 0, 0, 0, False, Memory()
    listed: set[str] = set()  # what the finder calls have listed so far

    def more() -> bool:  # job 152: at the first end with calls left the code searches the loose ends once and the loop goes on
        nonlocal dry, again
        ok = offer(pw, tools, st, offered, history, lambda rec: _log(path, {"turn": st["turns"], **rec}, settings))
        dry, again = (0, 0) if ok else (dry, again)
        return ok
    merge()  # the working file exists before the first prompt
    while st["turns"] < cap + MAX_BAD + 2 + min(st["repeats"], 2 * MAX_AGAIN) + bool(st.get("loose")):
        if time.monotonic() - t0 > WALL:
            base.note("pathway", "warn", f"Search loop: stopped after {int(WALL)} s of wall clock.")
            _log(path, {"turn": st["turns"], "error": "wall clock budget used"}, settings)
            return
        st["turns"] += 1
        left = cap - st["calls"]
        try:
            rep = llm.ask_json(_system(pw, template, left), _user(history), version, fresh=fresh)
        except LLMError as e:
            if st.get("loose") == st["turns"] - 1:  # the call after the added result: the loop ends as it would have without it
                base.note("pathway", "info", f"Search loop: the call after the loose-end result failed, so the loop ended as it would have: {e}")
                return
            base.note("pathway", "warn", f"Search loop: the LLM call failed, so the loop stopped: {e}")
            _log(path, {"turn": st["turns"], "error": f"LLM call failed: {e}"}, settings)
            return
        data = rep.data if isinstance(rep.data, dict) else {}
        steps = data.get("steps")
        had = _tally(pw)
        if isinstance(steps, list) and steps:
            empty = all(r.status == "possible" for r in pw.reactions)  # as the prompt showed it
            for raw in steps:
                _take(base, raw, tools, items, keys, st, path, settings)
            for j in (j for s, _, _ in items for j in s.joins):  # job 92: the joins not marked yet are this reply's
                j.setdefault("first", empty and j["to"] == "subject")
            merge()
        if any(new > old for new, old in zip(_tally(pw), had)):
            dry = 0
        elif searched:  # this reply is the first to see the last counted search's result
            dry += 1
        searched = False
        name = str(data.get("tool") or "")
        if data.get("done") or left <= 0:
            if more():
                continue
            return
        if dry >= MAX_DRY:
            if more():
                continue
            base.note("pathway", "info", f"Search loop: stopped, {MAX_DRY} searches in a row added no step and raised no status.")
            _log(path, {"turn": st["turns"], "error": f"{MAX_DRY} searches in a row added nothing"}, settings)
            return
        if not name:
            bad += 1
            _log(path, {"turn": st["turns"], "error": "the reply was no tool call and not done", "problems": rep.problems}, settings)
            if bad >= MAX_BAD:
                return
            continue
        bad = 0
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        key, label = key_of(name, args), f"{name} {json.dumps(args, ensure_ascii=False)[:200]}"
        if mem.seen_before(key):  # job 40: the same tool with the same arguments is answered from memory: no live call, none of the budget
            st["repeats"] += 1
            again += 1
            _log(path, {"turn": st["turns"], "tool": name, "args": args, "repeat": True, "of_call": mem.calls[key][0]}, settings)
            history.append((label, mem.again(key)))
            if again >= MAX_AGAIN:
                if more():
                    continue
                base.note("pathway", "warn", f"Search loop: stopped, the model repeated earlier calls {MAX_AGAIN} times in a row.")
                return
            continue
        again = 0
        st["calls"] += 1
        t1 = time.monotonic()
        try:
            out, err = tools.call(name, args), ""
        except Exception as e:  # noqa: BLE001 - a tool failure (ToolError, FetchError, a bad page) is one logged call, never a stop
            out, err = Out(""), f"{type(e).__name__}: {e}"
        _log(path, {"turn": st["turns"], "call": st["calls"], "tool": name, "args": args, "why": str(data.get("why") or "")[:200],
                    "ok": not err, "error": err[:300], "chars": len(out.text), "ids": out.ids, "ms": int((time.monotonic() - t1) * 1000)},
             settings)
        if is_empty(out.text, err):
            st["empty"] += 1
        searched = _counts(out, err, listed)
        shown = out.text or f"ERROR: {err}"
        mem.remember(key, st["calls"], shown)
        history.append((label, shown))


def _take(pw: Pathway, raw: Any, tools: Tools, items: list, keys: dict[str, int], st: dict, path: Path, settings: Any) -> None:
    """Parse one proposed step and check its source now, while everything shown so far is on record. A repeat with a better
    status replaces the stored step; any other repeat is logged, not counted."""
    src = raw.get("source") if isinstance(raw, dict) else None
    src = src if isinstance(src, dict) else {}
    step, why = step_from({**raw, "kind": "reaction", "quote": src.get("quote") or ""} if isinstance(raw, dict) else raw)
    if step is None:
        pw.note("pathway", "info", f"Search loop: a proposed step could not be read and was not used: {why}")
        _log(path, {"turn": st["turns"], "unreadable_step": why}, settings)
        return
    split_amounts(step, [ln for k, ln in tools.seen.lines.items() if not k.startswith("R-")])  # before the source check: "2 H2O" is water. Reactome prints no amounts
    key = " + ".join(sorted(name_key(p.name) for p in step.inputs)) + ">" + " + ".join(sorted(name_key(p.name) for p in step.outputs))
    v = ground(step, src, tools.seen)
    if v.record and not v.record.startswith("R-"):  # job 222, before the merge, so every later lookup reads the record's EC
        try:
            take_ec(step, v, tools.seen, tools._ecs)
        except FetchError:
            pass  # this step keeps the model's numbers
    text = " + ".join(p.name for p in step.inputs) + " -> " + " + ".join(p.name for p in step.outputs)
    if key in keys:
        old = items[keys[key]]
        better = RANK[v.status] > RANK[old[1].status]
        _log(path, {"turn": st["turns"], "step": text, "repeat": True, "status": v.status, "kept": "this one" if better else "the first",
                    "source": src, "reasons": v.reasons, "joins": step.joins}, settings)
        if not better:
            old[0].joins.extend(step.joins)  # job 92: a repeat may be the one that names the link
            return
        step.joins[:0] = old[0].joins
        st[old[1].status] -= 1
        items[keys[key]] = (step, v, text)
    else:
        keys[key] = len(items)
        items.append((step, v, text))
        st["steps_proposed"] += 1
        _log(path, {"turn": st["turns"], "step": text, "status": v.status, "source": src, "reasons": v.reasons, "joins": step.joins}, settings)
    st[v.status] += 1
    if v.status != ground(step, src, tools.seen, strict=False).status:  # what the table, currency and organism checks took away
        for t in v.tags:
            st[f"demoted_{t}"] += 1


def _unused(pw: Pathway, c0: int, p0: int) -> None:
    """Drop the compounds and proteins a joined step created (index c0 / p0 on) when nothing refers to them."""
    used = {x.ref for r in pw.reactions for x in r.inputs + r.outputs} | {c for t in pw.transports for c in t.cargo}
    prot = {e for r in pw.reactions for e in r.enzymes} | {e for t in pw.transports for e in t.transporters}
    pw.compounds[c0:] = [c for c in pw.compounds[c0:] if c.id in used]
    pw.proteins[p0:] = [p for p in pw.proteins[p0:] if p.id in prot]


def _merge(pw: Pathway, base: Pathway, items: list, tools: Tools, papers: list, run_dir: Path, st: dict, settings: Any) -> None:
    """pw = the pathway the loop found plus every step proposed so far, then <run>/pathway.json = pw. Both change only when the
    whole merge worked, so a crash keeps what the last merge wrote."""
    work, got = copy.deepcopy(base), []
    st.update(joined=0, skipped=0, papers={})
    _apply(work, items, tools, got, run_dir, st)
    if "links" in work.run:
        pw.run["links"] = work.run["links"]
    mark(work)  # job 88, over all of ``work``: a step a later one connects is judged again at the next merge
    for k in ("papers", "places", "compounds", "proteins", "reactions", "transports", "notes"):
        setattr(pw, k, getattr(work, k))
    papers.extend(x for x in got if x[0] not in {p[0] for p in papers})
    _save(pw, base, run_dir, settings)


def _save(pw: Pathway, base: Pathway, run_dir: Path, settings: Any) -> None:
    shown = copy.deepcopy(pw)
    _scrub(shown, settings, "")  # no key or login in a file on disk, as at the run's end
    tmp = run_dir / "pathway.json.tmp"
    try:
        shown.save(tmp)
        tmp.replace(run_dir / "pathway.json")  # atomic: a reader sees the old file or the new one
    except OSError as e:  # a reader holding the file open (Windows) costs one write, not the loop
        base.note("pathway", "warn", f"Search loop: pathway.json could not be written after a merge ({type(e).__name__}).")


def _apply(pw: Pathway, items: list, tools: Tools, papers: list, run_dir: Path, st: dict) -> None:
    """Merge the steps (as possible, so the Merger never promotes a step), then set each new step's status from its verdict.
    A step the pathway already has gains evidence and a note and nothing else: no side molecule, no scope change, no status;
    a stated or filled one also keeps the enzymes it cites. Compounds and proteins the join created for nothing are removed."""
    if not items:
        return
    names = [p.name for s, _, _ in items for p in s.inputs + s.outputs]
    had = len(pw.compounds)
    joins = [(a, b) for a, b, _ in pairs(names + [c.name for c in pw.compounds])]
    links: dict[str, list] = {}  # job 92: the model's joins, per reaction one of its own steps created (build/scope.py)
    for step, v, text in items:
        known = {p.id for p in pw.papers}
        evs = v.evidence if v.status != "possible" else [e for e in v.evidence if not (e.kind == "paper" and e.paper not in known)] or [
            Evidence(kind="common_sense", note="proposed by the search loop; the paper it names is not one this run keeps")]
        evs = [dataclasses.replace(e, note=e.note.replace(LOOP, GO)) if e.accession in tools.proven and LOOP in (e.note or "")
               else e for e in evs]  # job 92: the go tool listed this id (it may be a later call), so the link rule covers the step
        m = Merger(pw, joins)
        for c in pw.compounds:
            for s in c.synonyms:
                m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
        step = dataclasses.replace(step, certainty="possible", paper="")  # the stored step stays as proposed for the next merge
        snap, before, c0, p0 = copy.deepcopy(pw.reactions), len(pw.reactions), len(pw.compounds), len(pw.proteins)
        m.add_step(step, evs[0])
        new = pw.reactions[-1] if len(pw.reactions) > before else None
        if new is None:
            old = {x.id: x for x in snap}
            r = next((x for x in pw.reactions if len(x.evidence) > len(old[x.id].evidence)), None)
            if r is None:
                st["skipped"] += 1
                continue
            o = old[r.id]
            cited = [e for e in r.enzymes if e not in o.enzymes] if v.status != "possible" else []
            r.inputs, r.outputs, r.reversible, r.scope, r.status, r.ec, r.place = o.inputs, o.outputs, o.reversible, o.scope, o.status, o.ec, o.place
            # job 40: a `possible` KEGG step is read by orient._plain(), which wants every evidence to be a plain KEGG citation. The loop's
            # "common sense" (why it held the step) and a Rhea or Reactome id would make it fail (heme R03197 lost its promotion that way), so
            # such a step gets no Rhea or Reactome evidence from the loop (a quote still counts); the note below names the other source. Any other step gets every source but
            # the "common sense"
            keg = o.status == "possible" and any(e.kind == "db" and e.db == "KEGG" for e in o.evidence)
            skipped = [e for e in evs if e.kind == "common_sense" or (keg and e.kind == "db" and e.db != "KEGG")]
            r.evidence = o.evidence + [e for e in r.evidence if e not in o.evidence and e not in skipped]
            evs = [e for e in evs if e not in skipped]
            seen_ids = ", ".join(dict.fromkeys(e.accession for e in skipped if e.accession))
            r.enzymes = o.enzymes + cited
            _unused(pw, c0, p0)
            st["joined"] += 1
            pw.note(r.id, "info", f"Search loop: the step was already there; the loop's {v.status} source ({text}) was added as evidence, "
                    "and nothing else of the step was changed." + (f" {seen_ids} is also a tool result for it; it is named here and not added as evidence, "
                                                                   "so the KEGG gates still read the step as a plain KEGG step." if seen_ids else ""))
            r_ = r
        else:
            r_ = new
            if "picked" not in v.tags:
                links[new.id] = []
            r_.status = v.status
            dup = copy_of_solid(pw, r_) if "k4" in v.tags else ""  # job 43: an id that outweighs the model's "possible" never makes a second copy of a solid step
            if dup:
                r_.status = "possible"
                pw.note(r_.id, "info", f"Search loop: a database result names this step, but it stays possible: {dup}.")
            else:
                pw.note(r_.id, "info", "Search loop: a KEGG tool reply listed this reaction between compounds already in the pathway and the model "
                        "never proposed it, so it is possible (dashed, not in SBML); the KEGG gates decide whether it goes solid." if "picked" in v.tags else
                        "Search loop: " + {
                    "stated": "a paper the loop read states this step (the quote is in a passage a tool showed).",
                    "filled": "a database result the loop got names this step (the id is in a tool result and the organism has a gene for it).",
                    "possible": "the model proposed this step, but no tool result backs it (" + "; ".join(v.reasons or ["it calls it possible"])
                                + "), so it stays possible: dashed, not in SBML."}[v.status])
        if v.note and new is not None:  # a step that was already there keeps its own numbers, so nothing is said of it
            r_.ec = list(v.ec)
            pw.note(r_.id, "info", v.note)
        if r_.id in links:  # a repeated step repeats its join
            links[r_.id] += [j for j in step.joins if j not in links[r_.id]]
        for e in evs[1:]:
            _add_ev(r_.evidence, e)
        for e in evs if v.status == "stated" else []:
            pid = e.paper or ""
            if e.kind == "paper" and pid not in known and pid.removeprefix("PMID:") in tools.fetched:
                _adopt(pw, Doc(pid, tools.fetched[pid.removeprefix("PMID:")], "species not stated", False), papers, run_dir, st,
                       found_by="agent")
    if any(s.joins for s, _, _ in items):  # job 92: replies of the old form name no link anywhere, and then the rule does not run
        pw.run["links"] = links
    for c in pw.compounds[had:]:  # job 81: a KEGG reaction the loop read names this very compound, so its KEGG id is read, not guessed
        if not c.kegg and (cid := tools.seen.cids.get(c.name)):
            c.kegg = cid
            c.evidence.append(Evidence(kind="db", db="KEGG", accession=cid, note="the KEGG compound of this name in a KEGG reaction the search loop read"))
