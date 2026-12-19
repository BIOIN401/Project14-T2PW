"""The grounding check of the search loop (llm/agent.py), in code and with no network.

A step the model proposes keeps its status only when its source points at something a tool returned in this run:
- a quote (six words or more) that occurs, whitespace and punctuation folded, in the text a tool showed for that PMID, and
  that names at least two of the step's compounds and enzymes (the rule of the gap search, second_look.accept_steps);
- a KEGG R number, a Rhea id or a Reactome id that a tool returned, on a result line that names one of the step's compounds.
Quote passes: `stated` (the paper says it, as in the gap search). Only an id passes: `filled` (a database says it, as in the
KEGG frame). Neither: `possible` (dashed, left out of SBML). Nothing is dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..model import Evidence
from ..vendor.currency import is_currency
from .schema import Step
from .second_look import MIN_QUOTE, _norm, _says

ID_DB = ((re.compile(r"R\d{5}"), "KEGG"), (re.compile(r"RHEA:\d+"), "Rhea"), (re.compile(r"R-[A-Z]{3}-\d+"), "Reactome"))
LOOP = "found by the search loop"


@dataclass
class Verdict:
    status: str                                  # stated | filled | possible
    evidence: list[Evidence] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)   # why a part of the source failed


def canon_id(raw: object) -> str:
    s = str(raw or "").strip().upper().replace(" ", "")
    return "RHEA:" + s[4:].lstrip(":") if s.startswith("RHEA") else s


def _bare(n: str) -> str:
    return re.sub(r"^(l|d|dl) ", "", _norm(n))


def check_quote(st: Step, pmid: str, quote: str, shown: dict[str, str]) -> str:
    """'' when the quote is grounded, else the reason."""
    q = _norm(quote or "")
    if len(q.split()) < MIN_QUOTE:
        return "the quote has fewer than six words"
    if pmid not in shown:
        return f"no tool showed the text of PMID {pmid or '?'}"
    if f" {q} " not in f" {_norm(shown[pmid])} ":
        return "the quote is not in the text shown for that PMID"
    enz = [n for e in st.enzymes for n in (e.name, e.gene) if n]
    bare = f" {q} "
    for n in sorted(enz, key=len, reverse=True):  # "squalene synthase" does not name the compound squalene (as llm/kegg_papers.py)
        bare = bare.replace(f" {_norm(n)} ", " ") if _norm(n) else bare
    comps = sum(_says(bare.strip(), [p.name]) for p in {p.name: p for p in st.inputs + st.outputs if not is_currency(p.name)}.values())
    if not (comps >= 2 or (comps >= 1 and _says(q, enz))):
        return "the quote does not name two of the step's compounds, or one compound and its enzyme"
    return ""


def check_id(st: Step, ident: str, lines: dict[str, str]) -> str:
    """'' when a tool returned the id and its result line names one of the step's compounds, else the reason."""
    if ident not in lines:
        return f"no tool returned {ident or 'an id'}"
    line = _norm(lines[ident])
    if not any(_bare(p.name) and f" {_bare(p.name)} " in f" {line} " for p in st.inputs + st.outputs if not is_currency(p.name)):
        return f"the result line of {ident} names none of the step's compounds"
    return ""


def ground(st: Step, source: object, shown: dict[str, str], lines: dict[str, str]) -> Verdict:
    """The verdict for one step. ``shown``: PMID -> text the tools showed. ``lines``: id -> the result line that held it."""
    src = source if isinstance(source, dict) else {}
    pmid = re.sub(r"\D", "", str(src.get("pmid") or "").removeprefix("PMID:"))
    ident = canon_id(src.get("id"))
    why: list[str] = []
    ev: list[Evidence] = []
    stated = filled = False
    if src.get("quote"):
        bad = check_quote(st, pmid, str(src["quote"]), shown)
        if bad:
            why.append(bad)
        else:
            stated = True
            ev.append(Evidence(kind="paper", paper=f"PMID:{pmid}", quote=" ".join(str(src["quote"]).split()),
                               note=f"from another paper, {LOOP}"))
    if ident:
        bad = check_id(st, ident, lines)
        db = next((d for rx, d in ID_DB if rx.fullmatch(ident)), "")
        if bad or not db:
            why.append(bad or f"{ident} is no KEGG, Rhea or Reactome id")
        else:
            filled = True
            ev.append(Evidence(kind="db", db=db, accession=ident, note=f"{db} reaction {ident}, {LOOP}: {lines[ident][:200]}"))
    if not (src.get("quote") or ident):
        why.append("the step names no source")
    if st.certainty == "possible" or not (stated or filled):
        return Verdict("possible", ev or [Evidence(kind="common_sense", note=f"proposed by the search loop; {'; '.join(why) or 'the model calls it possible'}")], why)
    return Verdict("stated" if stated else "filled", ev, why)
