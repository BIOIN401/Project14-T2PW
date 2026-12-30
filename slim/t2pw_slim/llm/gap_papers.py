"""Gap search: after the second look, look for the missing step in OTHER papers (ERRORS.md B1 to B3).

Only gaps on the route to the target molecule are searched (the rest are side products). For each one: search with the
gap compound, its neighbour on the step, the enzyme and the organism; read the best papers with readable full text;
take the passages nearest to the gap (embeddings, or a count of the gap names when the server is down); ask the second
look's gap prompt and apply its quote rule. A new step cites its own paper and the drawing marks it "from another
paper". Another species is used only when the run's species gives nothing, and says so. Everything is capped by the
constants below, which are not settings, and every search, refusal and cap is a note.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..inputs import pubmed
from ..inputs.search import epmc_query, epmc_query_any, ncbi_term, ncbi_term_any, organism_score, search_free
from ..inputs.target import names_in, target_names
from ..lookup.quote_org import not_checked
from ..model import Paper, Pathway
from ..rag.chunk import windows
from ..rag.embed import RagError, embed
from ..rag.retrieve import _cos
from .client import LLMError
from .schema import fill, load_prompt, parse_extraction
from .second_look import MAX_GAPS, _describe, _name, accept_steps, gaps, title_matches

MAX_GAPS_SEARCHED = 3   # gaps searched per run (one gap ask each)
MAX_EXTRA_PAPERS = 3    # papers read per run, whatever the number of gaps
PAPERS_PER_GAP = 2      # papers kept for one gap
JUDGED_PER_SEARCH = 5   # relevance calls in one search (one batch)
MAX_BATCHES = 3         # searches per run: the run's species first, then any species
MAX_FETCHES = 6         # full-text fetches per run, abstract-only ones included
TOP_PASSAGES = 3        # windows shown to the model per gap


@dataclass
class Gap:
    cid: str
    kind: str        # unmade (nothing makes it) | unused (nothing uses it)
    other: str       # the compound on the other side of the step it hangs on
    enzyme: str = ""


@dataclass
class Doc:
    pid: str
    got: Any         # inputs.pubmed.Fetched
    species: str
    same: bool


def route_gaps(pw: Pathway, extra: Any = ()) -> list[Gap]:
    """Gaps of ``gaps()`` that lie on the route from the pathway's first compounds to the target.

    Only a broken route has gaps on it: if the target can be reached from the start, every loose end is a side branch.
    An unmade input is on the route when its step leads on to the target. An unused output is on the route when its
    step is a tip the start reaches: no other output of it is used or goes on to the target (otherwise it is a side
    product of a step that carries on)."""
    steps = [r for r in pw.reactions if r.status != "possible" and r.scope != "neighbour"]
    main = lambda parts: [p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side]  # noqa: E731
    target = set(title_matches(pw, extra)[1])
    if not steps or not target:
        return []
    fwd: dict[str, set[str]] = {}
    back: dict[str, set[str]] = {}
    for r in steps:
        for a in main(r.inputs):
            for b in main(r.outputs):
                fwd.setdefault(a, set()).add(b)
                back.setdefault(b, set()).add(a)

    def closure(seed: set[str], edges: dict[str, set[str]]) -> set[str]:
        seen, todo = set(seed), list(seed)
        while todo:
            for n in edges.get(todo.pop(), ()):
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        return seen

    reach, leads = closure(set(main(steps[0].inputs)), fwd), closure(target, back)
    if target & reach:
        return []
    out: list[Gap] = []
    used = {x for r in steps for x in main(r.inputs)}
    unmade, unused = gaps(pw)
    enz = lambda r: pw.protein(r.enzymes[0]).name if r.enzymes and pw.protein(r.enzymes[0]) else ""  # noqa: E731
    for x in unmade:
        r = next((r for r in steps if x in main(r.inputs)), None)
        if x in leads and r and main(r.outputs):
            out.append(Gap(x, "unmade", main(r.outputs)[0], enz(r)))
    for y in unused:
        r = next((r for r in steps if y in main(r.outputs)), None)
        if y in reach and r and main(r.inputs) and not any(o in leads or o in used for o in main(r.outputs) if o != y):
            out.append(Gap(y, "unused", main(r.inputs)[0], enz(r)))
    return out


def _queries(a: str, b: str, enzyme: str, organism: str) -> tuple[str, str]:
    """Europe PMC and PubMed queries: the gap compound, and its neighbour or the enzyme, and the organism."""
    rest = [n.replace('"', "") for n in (b, enzyme) if n]
    a = a.replace('"', "")
    epmc = f"{epmc_query(a, '')} AND {epmc_query_any(rest, organism)}"
    ncbi = f"{ncbi_term(a, '')} AND {ncbi_term_any(rest, organism)}"
    return epmc, ncbi


def _passages(docs: list[Doc], query: str, names: list[str], settings: Any, pw: Pathway, post: Any
              ) -> list[tuple[str, str]]:
    """The windows nearest the gap, (paper id, text). Embeddings; if the server fails, the most gap names."""
    wins = [(d.pid, w) for d in docs for w in windows(d.got.text)]
    try:
        vec = embed([query] + [w for _, w in wins], settings, post)
        order = sorted(range(len(wins)), key=lambda i: -_cos(vec[0], vec[i + 1]))
    except RagError as e:
        pw.note("pathway", "info", f"Gap search: the embedding server did not answer ({e}), so passages are ranked "
                                   "by how many of the gap's names they hold.")
        count = {i: len(names_in(w, names)) for i, (_, w) in enumerate(wins)}
        order = [i for i in sorted(count, key=lambda i: -count[i]) if count[i]]
    return [wins[i] for i in order[:TOP_PASSAGES]]


def _find(pw: Pathway, f: Any, llm: Any, settings: Any, g: Gap, known: set[str], pool: dict[str, Doc],
          st: dict) -> list[Doc]:
    """The best papers for one gap: the run's species first; any other species only when it gave nothing."""
    a, b = _name(pw, g.cid), _name(pw, g.other)
    for same_run in (True, False):
        if st["batches"] >= MAX_BATCHES:
            pw.note("pathway", "info", f"Gap search: the cap of {MAX_BATCHES} searches was reached before {a}.")
            return []
        st["batches"] += 1
        epmc, ncbi = _queries(a, b, g.enzyme, pw.organism_names() if same_run else "")
        st["queries"].append({"gap": a, "europepmc": epmc, "pubmed": ncbi})
        try:
            passed, reasons = search_free(f, llm, settings, f"{pw.name} (the step between {a} and {b})",
                                          pw.organism_names() if same_run else "", epmc, ncbi, known, JUDGED_PER_SEARCH)
        except LLMError as e:  # ends the search for this gap only
            pw.note("pathway", "warn", f"Gap search for {a}: a relevance call failed, so this gap was not searched ({e}).")
            return []
        pw.note("pathway", "info", f"Gap search for {a} ({'run species' if same_run else 'any species'}): Europe PMC "
                f"{epmc} | PubMed {ncbi} | {len(passed)} paper(s) passed the relevance check"
                + (": PMID " + ", ".join(c.pmid for c in passed) if passed else "")
                + ("; " + "; ".join(reasons) if reasons else "") + ".")
        kept: list[Doc] = []
        for c in passed:
            if len(kept) >= PAPERS_PER_GAP:
                break
            d = pool.get(c.pmid)
            if d is None:
                if len(pool) >= MAX_EXTRA_PAPERS or st["fetches"] >= MAX_FETCHES:
                    pw.note("pathway", "info", f"Gap search: PMID {c.pmid} was not read because the cap of "
                            f"{MAX_EXTRA_PAPERS} extra papers or {MAX_FETCHES} fetches was reached.")
                    continue
                st["fetches"] += 1
                got = pubmed.fetch(f, settings, c.pmid)
                if not got.text or got.text_source == "abstract_only":
                    pw.note("pathway", "info", f"Gap search: PMID {c.pmid} was refused because only its abstract "
                            f"could be read ({got.fetch_reason or 'no full text'}).")
                    continue
                same = same_run or organism_score(pw.organism_names(), c.organism) == 1.0
                d = pool[c.pmid] = Doc(f"PMID:{c.pmid}", got, c.organism or "species not stated", same)
            kept.append(d)
        if kept:
            return kept
    return []


def fill_gaps(pw: Pathway, f: Any, llm: Any, settings: Any, run_dir: Path, papers: list, fresh: bool = False,
              post: Any = None) -> int:
    """Add steps for the route gaps from other papers. Returns how many steps were added. New paper texts are appended
    to ``papers`` (the run's list), so the checks later read them too."""
    missed: list = []  # the target's names from ChEBI (the name search uses them too), so "palmitic acid" is found for hexadecanoic acid
    syn = pw.run["title_names"] = target_names(f, pw.name, missed=missed)[1]  # the page reads them too (job 284)
    if missed:
        not_checked(pw, "ChEBI", "Gap search: the target's other names", missed[0])
    todo = route_gaps(pw, syn)[:MAX_GAPS_SEARCHED]
    st: dict = {"gaps": [], "queries": [], "papers": {}, "batches": 0, "fetches": 0, "asks": 0, "added": 0}
    pw.run["gap_search"] = st
    if not todo:
        why = ("no compound is named like the target" + (" as typed" if missed else "") if not title_matches(pw, syn)[1] else
               "the route to the target is complete or has no gap")
        pw.note("pathway", "info", f"Gap search: no gap lies on the route to the target ({why}), so no other paper "
                                   "was searched.")
        return 0
    known = {p.id.removeprefix("PMID:") for p in pw.papers}
    pool: dict[str, Doc] = {}
    version, template = load_prompt("gap")
    for g in todo:
        now = route_gaps(pw, syn)
        if g.cid not in {x.cid for x in now}:
            pw.note("pathway", "info", f"Gap search: {_name(pw, g.cid)} is no longer a gap (an earlier step closed it).")
            continue
        st["gaps"].append(_name(pw, g.cid))
        docs = _find(pw, f, llm, settings, g, known, pool, st)
        if not docs:
            pw.note("pathway", "info", f"Gap search: no other paper with readable full text for {_name(pw, g.cid)}.")
            continue
        a, b = _name(pw, g.cid), _name(pw, g.other)
        names = {x.cid: [_name(pw, x.cid)] + list(pw.compound(x.cid).synonyms) for x in now}
        look = [n for n in names[g.cid] + [b, g.enzyme] if n]
        found = _passages(docs, f"{pw.name}: the step between {a} and {b} {g.enzyme}", look, settings, pw, post)
        if not found:
            pw.note("pathway", "info", f"Gap search: no passage of the other papers names {a}, so it was not asked.")
            continue
        unmade, unused = [x.cid for x in now if x.kind == "unmade"], [x.cid for x in now if x.kind == "unused"]
        system = fill(template, pathway=pw.name, organism=pw.organism, steps=_describe(pw),
                      unmade="\n".join("- " + _name(pw, c) for c in unmade[:MAX_GAPS]) or "(none)",
                      unused="\n".join("- " + _name(pw, c) for c in unused[:MAX_GAPS]) or "(none)")
        st["asks"] += 1
        try:
            rep = llm.ask_json(system, "\n\n".join(f"Paper {p}\n\n{t}" for p, t in found), version,
                               require="steps", fresh=fresh)
        except LLMError as e:
            pw.note("pathway", "warn", f"Gap search: the LLM call failed: {e}")
            continue
        _save(run_dir / "llm", st["asks"], rep, [p for p, _ in found])
        ex = parse_extraction(rep.data if isinstance(rep.data, dict) else {})
        added = accept_steps(pw, ex, found, names, unmade, unused, "Gap search",
                             "found in {pid}, another paper than the one given, for the gap at",
                             again="{pid} also states this step, but the paper that gave it calls it unclear, so it "
                                   "stays possible",
                             merged="also stated by {pid}, found by the gap search; the step was already there")
        used = [d for d in docs if any(e.paper == d.pid for r in pw.reactions for e in r.evidence)]
        for d in used:  # a quote that only joined an existing step still cites its paper, so the paper joins the run
            _adopt(pw, d, papers, run_dir, st)
            for r in pw.reactions:
                for e in r.evidence:
                    if e.paper == d.pid and not e.note:
                        e.note = "from another paper" + ("" if d.same else f", another species ({d.species})")
        if not used:
            pw.note("pathway", "info", f"Gap search: {', '.join(dict.fromkeys(p for p, _ in found))} gave no "
                    f"step for {a}.")
        for r, pid in added:
            doc = next(d for d in docs if d.pid == pid)
            pw.note(r.id, "info", f"Gap search: from {pid}, not the paper the run was given. It studies {doc.species}"
                    + ("." if doc.same else f", not {pw.organism}: the step may not hold in this organism."))
        st["added"] += len(added)
    return st["added"]


def _adopt(pw: Pathway, doc: Doc, papers: list, run_dir: Path, st: dict, found_by: str = "gap_search") -> None:
    """The paper joins the run, once: its record, its text for the checks, a copy under papers/."""
    if doc.pid in st["papers"]:
        return
    from ..run import slug
    g = doc.got
    pw.papers.append(Paper(id=doc.pid, title=g.title, year=g.year, journal=g.journal or None, authors=g.authors,
                           pmcid=g.pmcid or None, doi=g.doi or None, text_source=g.text_source, chars=len(g.text),
                           found_by=found_by))
    st["papers"][doc.pid] = {"organism": doc.species, "same_species": doc.same}
    papers.append((doc.pid, g.title, g.text))
    (run_dir / "papers").mkdir(parents=True, exist_ok=True)
    (run_dir / "papers" / f"{slug(doc.pid)}.txt").write_text(f"# {g.title}\n\n{g.text}", encoding="utf-8")


def _save(llm_dir: Path, n: int, rep: Any, pids: list[str]) -> None:
    llm_dir.mkdir(parents=True, exist_ok=True)
    (llm_dir / f"gap_search_{n}.json").write_text(json.dumps(
        {"papers": pids, "provider": rep.provider, "model": rep.model, "cached": rep.cached,
         "problems": rep.problems, "raw": rep.raw}, indent=2, ensure_ascii=False), encoding="utf-8")
