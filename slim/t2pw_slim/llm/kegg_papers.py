"""Open papers as extra evidence for the KEGG frame (ERRORS.md A7), after the gap search.

One search (the run's species, the pathway name and the KEGG enzyme names) finds open full-text papers; at most
MAX_PAPERS are read. A sentence is added to a KEGG step as evidence when it names both main compounds, or one
compound and the enzyme, as whole words. No LLM reads the texts: the only AI calls are the search's relevance
checks on abstracts (search_free, at most JUDGED). A step with no such sentence stays KEGG-only.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..build.merge import _add_ev, short_quote
from ..inputs import pubmed
from ..inputs.search import epmc_query_any, ncbi_term_any, search_free
from ..lookup.http import FetchError
from ..model import Evidence, Paper, Pathway
from .client import LLMError
from .second_look import _norm, _says

MAX_PAPERS = 2   # open papers read per run (as in the gap search)
MAX_FETCHES = 4  # full-text fetches, refused abstract-only ones included
JUDGED = 5       # relevance calls in the one search
MAX_ENZYME_NAMES = 6


def _names(pw: Pathway, ref: str) -> list[str]:
    el = pw.by_id().get(ref)
    out = [el.name] + list(getattr(el, "synonyms", []) or [])[:6] if el else []
    out += [re.sub(r"^[LD]-", "", n) for n in out]  # KEGG says L-histidinol phosphate, a paper histidinol phosphate
    return [n for n in dict.fromkeys(out) if len(_norm(n)) >= 4]


def sentence_for(pw: Pathway, r: Any, docs: list[tuple[str, list[str]]]) -> tuple[str, str] | None:
    """(paper id, sentence) for the first sentence that names the step's input and output, or one of them and the enzyme."""
    main = lambda parts: [p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side]  # noqa: E731
    ins, outs = [n for x in main(r.inputs) for n in _names(pw, x)], [n for x in main(r.outputs) for n in _names(pw, x)]
    enz = [n for e in r.enzymes for n in _names(pw, e) if not n.startswith("EC ")]
    for pid, sents in docs:
        for s in sents:
            q = _norm(s)
            a, b = _says(q, ins), _says(q, outs)
            if (a and b) or ((a or b) and _says(q, enz)):
                return pid, s
    return None


def add_open_evidence(pw: Pathway, f: Any, llm: Any, settings: Any, run_dir: Path, papers: list) -> int:
    """Returns how many KEGG steps got a sentence from an open paper."""
    steps = [r for r in pw.reactions if any(e.db == "KEGG" for e in r.evidence)]
    if not steps:
        return 0
    # the pathway name, and the names of the KEGG enzymes: the bare target ("histidine") alone finds kinases and probes
    enz = [p.name for r in steps for e in r.enzymes if (p := pw.protein(e)) and not p.name.startswith("EC ")]
    names = [pw.name] + list(dict.fromkeys(enz))[:MAX_ENZYME_NAMES]
    epmc, ncbi = epmc_query_any(names, pw.organism), ncbi_term_any(names, pw.organism)
    known = {p.id.removeprefix("PMID:") for p in pw.papers}
    try:
        passed, reasons = search_free(f, llm, settings, pw.name, pw.organism, epmc, ncbi, known, JUDGED)
    except (LLMError, FetchError) as e:
        pw.note("pathway", "warn", f"KEGG frame: the search for open papers failed ({e}), so the steps cite KEGG only.")
        return 0
    docs, got_by_pid, fetches = [], {}, 0
    for c in passed:
        if len(docs) >= MAX_PAPERS or fetches >= MAX_FETCHES:
            break
        fetches += 1
        got = pubmed.fetch(f, settings, c.pmid)
        if not got.text or got.text_source == "abstract_only":
            reasons.append(f"PMID {c.pmid} refused: only its abstract could be read")
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", got.text) if 6 <= len(s.split()) <= 80]
        docs.append((f"PMID:{c.pmid}", sents))
        got_by_pid[f"PMID:{c.pmid}"] = got
    hits: dict[str, int] = {}
    for r in steps:
        found = sentence_for(pw, r, docs)
        if found:
            pid, s = found
            _add_ev(r.evidence, Evidence(kind="paper", paper=pid, quote=short_quote(s),
                                         note="open paper found for the KEGG frame; sentence matched by name, no AI"))
            hits[pid] = hits.get(pid, 0) + 1
    for pid, n in hits.items():  # a paper cited by a step joins the run: record, text for the checks, a copy
        g = got_by_pid[pid]
        pw.papers.append(Paper(id=pid, title=g.title, year=g.year, journal=g.journal or None, authors=g.authors,
                               pmcid=g.pmcid or None, doi=g.doi or None, text_source=g.text_source, chars=len(g.text),
                               found_by="kegg_frame"))
        papers.append((pid, g.title, g.text))
        (run_dir / "papers").mkdir(parents=True, exist_ok=True)
        from ..run import slug
        (run_dir / "papers" / f"{slug(pid)}.txt").write_text(f"# {g.title}\n\n{g.text}", encoding="utf-8")
    pw.run["kegg"]["open_papers"] = {"read": [d[0] for d in docs], "steps_with_sentence": sum(hits.values()),
                                     "steps": len(steps), "europepmc": epmc, "pubmed": ncbi}
    pw.note("pathway", "info", f"KEGG frame, open papers: searched Europe PMC {epmc} | PubMed {ncbi}; {len(passed)} "
            f"paper(s) passed the relevance check, {len(docs)} with full text read ("
            f"{', '.join(d[0] for d in docs) or 'none'}); {sum(hits.values())} of {len(steps)} KEGG steps got a sentence"
            + ("; " + "; ".join(reasons[:3]) if reasons else "") + ".")
    return sum(hits.values())
