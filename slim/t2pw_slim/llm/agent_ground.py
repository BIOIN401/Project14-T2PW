"""The grounding check of the search loop (llm/agent.py), in code and with no network.

A step the model proposes keeps its status only when its source points at something a tool returned in this run:
- a quote (six words or more) that occurs, punctuation and whitespace folded, in ONE passage a tool showed for that PMID, that
  is running text (never a table row: EC numbers, locus tags, tabs or bars, mostly names and ids), and that names two of the
  step's compounds, or one compound and its enzyme (enzyme names do not count as the compound), as the gap search requires;
- a KEGG R number, a Rhea id or a Reactome id that a tool returned, whose equation names one of the step's compounds,
  whose reaction has at least one compound that is not currency (ATP, H2O, NAD+, CoA ...; a currency compound the pathway is
  named for, or one of its cofactor pair, counts in a step of cofactors alone that does not cycle it), and whose organism check passes (the
  KEGG frame's rule: the run's organism has a gene for the reaction's EC number; a reaction that cannot be checked fails).
Quote passes: `stated` (the paper says it, as in the gap search). Only an id passes: `filled` (a database says it, as in the
KEGG frame). Neither: `possible` (dashed, left out of SBML). Nothing is dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

from ..inputs.target import target_of
from ..lookup.kegg_cpd import other_mark
from ..lookup.kegg_parse import equation
from ..model import Evidence, Pathway, Reaction
from ..vendor.currency import family, is_currency, pair_group
from .schema import Part, Step
from .second_look import MIN_QUOTE, _norm, _says

ID_DB = ((re.compile(r"R\d{5}"), "KEGG"), (re.compile(r"RHEA:\d+"), "Rhea"), (re.compile(r"R-[A-Z]{3}-\d+"), "Reactome"))
LOOP = "found by the search loop"
EC = re.compile(r"\bEC\s*\d+\.[\d\-]+\.[\d\-]+\.[\dn\-]+", re.I)
LOCUS = re.compile(r"\b(?:At[1-5CM]g\d{4,5}|AT[1-5CM]G\d{4,5}|Os\d{2}g\d{5,7}|LOC_Os\d+g\d+|Rv\d{4}c?|Solyc\d{2}g\d+|Zm\d{5,}|b\d{4}|[A-Z]{3}\d{5,}\w*)\b")
WORDS = {"the", "of", "is", "are", "was", "were", "by", "to", "in", "a", "an", "and", "from", "into", "that", "which", "with", "for", "as", "it"}


AMOUNT = re.compile(r"([2-9]|[1-9]\d+)\s+(\S.*)")
JOINED = re.compile(r"\s+\+\s+")
TERM = re.compile(r"\s+(?:\+|<?=>?)\s+|\s+\|\s+")  # what stands between the molecules of a shown result line


def split_amounts(st: Step, lines: Iterable[str]) -> None:
    """Job 74 (A55): the model copies an equation a tool showed, amount and all ("3 L-Serine"). Only a whole term of a shown
    line is read as amount plus name, so the database decides; a name that merely starts with a number stays. A coef the model gave stays.
    Job 135: "A + B" written as one name is two participants. Only a plus with a space on both sides splits ("NAD+", "(+)-limonene" stay).
    A coef on such a name belongs to neither molecule."""
    for side in (st.inputs, st.outputs):
        side[:] = [q for p in side for q in ([Part(n) for n in JOINED.split(p.name)] if JOINED.search(p.name) else [p])]
    terms = {t for ln in lines for t in TERM.split(ln)}
    for p in st.inputs + st.outputs:
        if p.name in terms and (m := AMOUNT.fullmatch(p.name)):
            p.name, p.coef = m[2], p.coef or float(m[1])


@dataclass
class Seen:
    """What the tools showed in this run."""
    shown: dict[str, list[str]] = field(default_factory=dict)    # PMID -> passages
    lines: dict[str, str] = field(default_factory=dict)          # id -> the result line
    parts: dict[str, list[str]] = field(default_factory=dict)    # id -> the names of the reaction's compounds
    sides: dict[str, tuple[list[str], list[str]]] = field(default_factory=dict)  # id -> (left names, right names) as the tool wrote them
    organism: Callable[[str], str] = lambda ident: ""            # id -> "" when the run's organism can have it, else why not
    cids: dict[str, str] = field(default_factory=dict)          # compound name a KEGG reaction showed -> its C number
    subject: frozenset[str] = frozenset()                        # currency families the pathway is about (subject_groups)
    title: frozenset[str] = frozenset()                          # the exact currency families it is named for (UTP, not UDP)


@dataclass
class Verdict:
    status: str                                                  # stated | filled | possible
    evidence: list[Evidence] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)             # why a part of the source failed
    tags: set[str] = field(default_factory=set)                  # which new check failed: organism, currency, table
    record: str = ""                                             # the database id that passed check_id
    ec: list[str] = field(default_factory=list)                  # job 222: the record's EC numbers, when the step took them
    note: str = ""                                               # and what it says about that


def term_ids(entry: str, into: dict[str, str]) -> dict[str, str]:
    """Job 81: {name: C number} of one KEGG reaction entry. DEFINITION names the compounds in EQUATION's order; a side whose
    two lines do not have the same number of terms gives nothing. ``into`` collects what was read; a name seen with two C numbers
    holds "", so it sets no id."""
    text = dict(re.findall(r"^(DEFINITION|EQUATION)\s+(.*(?:\n[ \t]+.*)*)", entry, re.M))
    for side, ids in zip(" ".join(text.get("DEFINITION", "").split()).split("<=>"), equation(" ".join(text.get("EQUATION", "").split()))):
        names = [re.sub(r"^\d+\s+", "", x.strip()) for x in re.split(r"\s\+\s", side) if x.strip()]
        if len(names) == len(ids):
            for n, (c, _) in zip(names, ids):
                if c.startswith("C"):
                    into[n] = c if into.get(n, c) == c else ""
    return into


def canon_id(raw: object) -> str:
    s = str(raw or "").strip().upper().replace(" ", "")
    return "RHEA:" + s[4:].lstrip(":") if s.startswith("RHEA") else s


GREEK = str.maketrans({"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ω": "omega"})


def _bare(n: str) -> str:
    return re.sub(r"^(l|d|dl) ", "", _norm(n.translate(GREEK)))


def is_table(quote: str) -> bool:
    """A table row or a list of ids, not a sentence: EC numbers, locus tags, tabs or bars, mostly names and ids."""
    toks = quote.split()
    if EC.search(quote) or LOCUS.search(quote) or "\t" in quote or "|" in quote:
        return True
    ids = sum(any(c.isdigit() for c in t) for t in toks)
    return ids * 3 > len(toks) or sum(t.casefold().strip(".,;:()") in WORDS for t in toks) < 2


def check_quote(st: Step, pmid: str, quote: str, shown: dict[str, list[str]]) -> tuple[str, str]:
    """('', '') when the quote is grounded, else (reason, tag)."""
    q = _norm(quote or "")
    if len(q.split()) < MIN_QUOTE:
        return "the quote has fewer than six words", ""
    if pmid not in shown:
        return f"no tool showed the text of PMID {pmid or '?'}", ""
    if not any(f" {q} " in f" {_norm(p)} " for p in shown[pmid]):
        return "the quote is not in one passage a tool showed for that PMID", ""
    if is_table(quote):
        return "the quote is table text (EC numbers, locus tags or ids), not a sentence", "table"
    enz = [n for e in st.enzymes for n in (e.name, e.gene) if n]
    bare = f" {q} "
    for n in sorted(enz, key=len, reverse=True):  # "squalene synthase" does not name the compound squalene (as llm/kegg_papers.py)
        bare = bare.replace(f" {_norm(n)} ", " ") if _norm(n) else bare
    comps = sum(_says(bare.strip(), [p.name]) for p in {p.name: p for p in st.inputs + st.outputs if not is_currency(p.name)}.values())
    if not (comps >= 2 or (comps >= 1 and _says(q, enz))):
        return "the quote does not name two of the step's compounds, or one compound and its enzyme", ""
    return "", ""


def no_main_side(inputs: list[str], outputs: list[str]) -> str:
    """Job 52: "input" or "output" when that side is empty or only water, H+ or cofactors whose pair is on the other side, else ""."""
    fi, fo = [family(n) for n in inputs], [family(n) for n in outputs]

    def has(fs: list, other: list) -> bool:
        groups = {pair_group(g) for g in other if g not in ("pi", "ppi")}
        return any(f is None or (f not in ("h2o", "h+") and not (pair_group(f) and pair_group(f) in groups)) for f in fs)
    return "input" if not has(fi, fo) else "output" if not has(fo, fi) else ""


def _group(name: str) -> str | None:
    """The cofactor pair a currency compound belongs to (NADH and NAD+ are one), else its family; None for any other compound."""
    fam = family(name)
    return pair_group(fam) or fam


def subject_groups(pathway: str) -> frozenset:
    """Job 145: the currency compounds the pathway is named for (the name is read as checks/off_route._goal reads it)."""
    return frozenset(map(_group, target_of(pathway).split(" and "))) - {None}


def title_families(pathway: str) -> frozenset:
    """The exact families the pathway is named for: UTP and UDP share a group, so the group cannot tell which one the step makes."""
    return frozenset(map(family, target_of(pathway).split(" and "))) - {None}


NUCLEOTIDE = {pair_group(f) for f in ("atp", "gtp", "utp", "ctp")}  # the phosphate arrows; NADH to NAD+ is a redox swap, not a way to make NAD


def makes_title(st: Step, title: frozenset) -> bool:
    """The step makes a nucleotide the pathway is named for (UDP to UTP in a UTP pathway): the title on the output side only, by exact family."""
    out, inp = ({family(p.name) for p in side} for side in (st.outputs, st.inputs))
    return any(pair_group(f) in NUCLEOTIDE for f in title & (out - inp))


def _names_step(st: Step, parts: list[str], subject: frozenset, title: frozenset = frozenset()) -> bool:
    """The equation names a compound of the step that is not currency. A step of currency alone must have the subject on one side
    only, and the step and the equation must hold the same compounds, water and protons aside: with one left out, a phosphatase reads
    as its kinase run backwards."""
    if named := [p.name for p in st.inputs + st.outputs if not is_currency(p.name)]:
        equation = _norm(" + ".join(parts).translate(GREEK))
        return any(_bare(n) and f" {_bare(n)} " in f" {equation} " for n in named)
    left, right = ({_group(p.name) for p in side} for side in (st.inputs, st.outputs))
    held = lambda names: {family(n) for n in names} - {"h2o", "h+"}  # noqa: E731
    return bool(subject & (left ^ right) or makes_title(st, title)) and held(p.name for p in st.inputs + st.outputs) == held(parts)


FULL_EC = re.compile(r"\d+\.\d+\.\d+\.n?\d+")
NUMBER = re.compile(r"(?i)EC\s*[\d.\-n]+")  # an enzyme "name" that is only a number


def _same_ends(st: Step, sides: tuple[list[str], list[str]]) -> bool:
    """A main input is on one side of the record and a main output on the other, by name. check_id asks for one shared compound, and
    a record that shares only one can be another reaction's (a neighbour of this step), whose EC says nothing about this one."""
    a, b = ({_bare(n) for n in side} for side in sides)
    x, y = ({_bare(p.name) for p in side if not is_currency(p.name)} for side in (st.inputs, st.outputs))
    return bool(x & a and y & b or x & b and y & a)


def take_ec(st: Step, v: Verdict, seen: Seen, ecs: Callable[[str], list[str]]) -> None:
    """Job 222: the model writes EC numbers from memory. When the record the step cites is this step's reaction and has EC numbers,
    none of them the step's or printed in a passage a tool showed (a paper's number stays), the step takes the record's (``v.ec``, set
    on the reaction at the merge). ``ecs`` reads a record's numbers.
    Only an enzyme the model gave a number takes the record's too, and a name that is only that number goes. An enzyme without one gets
    none: one protein serves several steps, and a number put on it changes what the lookups ask for all of them."""
    if not _same_ends(st, seen.sides.get(v.record, ([], []))):
        return
    full = [e for e in ecs(v.record) if FULL_EC.fullmatch(e)]
    held = [(e, x) for e in st.enzymes if (x := FULL_EC.findall(f"{e.ec or ''} {e.name if NUMBER.fullmatch(e.name) else ''}"))]
    own = list(dict.fromkeys(x for _, xs in held for x in xs))
    printed = {x for passages in seen.shown.values() for p in passages for x in FULL_EC.findall(p)}
    if not full or set(own) & (set(full) | printed):
        return
    for e, _ in held:
        if NUMBER.fullmatch(e.name):
            e.name = f"EC {full[0]}"
        e.ec = " ".join(full)
    v.ec, v.note = full, (f"Search loop: {v.record} is filed under EC {' '.join(full)}, so the step takes that"
                          + (f" and the model's EC {' '.join(own)} is dropped." if own else "; the model gave none."))


def check_id(st: Step, ident: str, seen: Seen) -> tuple[str, str]:
    """('', '') when a tool returned the id, its equation (never the enzyme's name) names a compound of the step, the reaction has a compound that is not
    currency (or is the pathway's subject) and the organism check passes; else (reason, tag)."""
    if ident not in seen.lines:
        return f"no tool returned {ident or 'an id'}", ""
    parts = seen.parts.get(ident, [])
    if not {None, *seen.subject} & {_group(n) for n in parts}:
        return f"{ident} names only currency compounds (ATP, water, NAD+, CoA ...)", "currency"
    if not _names_step(st, parts, seen.subject, seen.title):
        return f"the equation of {ident} names none of the step's compounds, or the step is only currency and the pathway's own molecule is not made by it", ""
    if wrong := next((p.name for p in st.inputs + st.outputs if other_mark(p.name, seen.parts[ident])), ""):  # job 105: D- is never L-
        return f"{ident} writes the other D or L form of {wrong}", ""
    if (side := no_main_side([p.name for p in st.inputs], [p.name for p in st.outputs])) and not makes_title(st, seen.title):  # job 52: row 14 r2 was only water -> ACP + acid
        return f"the step has no main {side}: its {side}s are only water, ions, cofactors or their partners, so an id cannot make it solid", "currency"
    why = seen.organism(ident)
    return (f"{ident}: {why}", "organism") if why else ("", "")


def ground(st: Step, source: object, seen: Seen, strict: bool = True) -> Verdict:
    """The verdict for one step. ``strict`` False leaves out the table, currency and organism checks (the loop counts what they demote)."""
    src = source if isinstance(source, dict) else {}
    pmid = re.sub(r"\D", "", str(src.get("pmid") or "").removeprefix("PMID:"))
    ident = canon_id(src.get("id"))
    why: list[str] = []
    tags: set[str] = set()
    ev: list[Evidence] = []
    held: list[Evidence] = []
    stated = filled = False
    record = ""
    if src.get("quote"):
        bad, tag = check_quote(st, pmid, str(src["quote"]), seen.shown)
        if bad and (strict or tag != "table"):
            why.append(bad)
            tags |= {tag} - {""}
        else:
            stated = True
            ev.append(Evidence(kind="paper", paper=f"PMID:{pmid}", quote=" ".join(str(src["quote"]).split()),
                               note=f"from another paper, {LOOP}"))
    if ident:
        bad, tag = check_id(st, ident, seen)
        db = next((d for rx, d in ID_DB if rx.fullmatch(ident)), "")
        if (bad and (strict or tag not in ("currency", "organism"))) or not db:
            why.append(bad or f"{ident} is no KEGG, Rhea or Reactome id")
            tags |= {tag} - {""}
            if db and tag in ("currency", "organism") and ident in seen.lines:  # job 40: the tool did return it and it names the step; the gate
                held.append(Evidence(kind="db", db=db, accession=ident,    # holds it, so say what the tool said, not "common sense"
                                     note=f"{db} reaction {ident}, {LOOP}, held: {bad}: {seen.lines[ident][:200]}"))
        else:
            filled, record = True, ident
            ev.append(Evidence(kind="db", db=db, accession=ident, note=f"{db} reaction {ident}, {LOOP}: {seen.lines[ident][:200]}"))
    if not (src.get("quote") or ident):
        why.append("the step names no source")
    if not filled and (st.certainty == "possible" or not stated):  # job 40: an id a tool returned and every check passed outweighs the model's "possible"
        return Verdict("possible", ev or held or [Evidence(kind="common_sense", note=f"proposed by the search loop; {'; '.join(why) or 'the model calls it possible'}")], why, tags)
    return Verdict("stated" if stated else "filled", ev, why, tags | ({"k4"} if filled and not stated and st.certainty == "possible" else set()), record)


def copy_of_solid(pw: Pathway, r: Reaction) -> str:
    """Job 43 (the job 40 review, finding 1): why a step the search loop just added is a copy of a solid step, "" when it is not. A solid step
    that cites the same database accession, or has the same main compounds on both sides, makes it one (plastoquinol r7 and r6 both cite R09250).
    Job 145: two steps with no main compound are compared by all they hold, water and protons aside, a cofactor by its family."""
    def main(x: Reaction) -> tuple:
        sides = [[c for p in s if (c := pw.compound(p.ref))] for s in (x.inputs, x.outputs)]
        kept = tuple(frozenset(c.id for c in s if not c.side) for s in sides)
        return kept if any(kept) else tuple(frozenset(family(c.name) or c.id for c in s) - {"h2o", "h+"} for s in sides)
    acc = {e.accession for e in r.evidence if e.kind == "db" and e.accession}
    for x in pw.reactions:
        if x is r or x.status == "possible":
            continue
        if shared := sorted(acc & {e.accession for e in x.evidence if e.accession}):
            return f"solid step {x.id} already cites {shared[0]}"
        if main(x) == main(r):
            return f"solid step {x.id} has the same main compounds on both sides"
    return ""
