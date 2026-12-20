"""Quote organism check (job 35, ERRORS.md A21): a step the paper states about ANOTHER organism needs the target organism to have it too.

A quoted step is `stated`, and none of the organism gates (kegg.py, kegg_split.py, kegg_promote.py, agent_tools.organism_reason) looks at it. A review of the
shikimate pathway gave 34 bacterial, fungal and other-plant steps to Arabidopsis (job 34, causes C1 and C2). The product owner's rule:
- a quote from a paper (or a passage) about the target organism keeps today's behaviour, the paper wins;
- any other quote stays solid only when the same reaction is confirmed in the target organism (lookup/quote_confirm.py: a KEGG gene for its
  EC or orthologs, a KEGG reaction found by its compounds that has one, a reviewed UniProt entry of the right taxon, or, for a reaction with no
  EC and no ortholog, the organism's own KEGG map). The species of the paper and what confirmed it go on the paper evidence;
- when it is not confirmed the step becomes `possible` (dashed, left out of the SBML), with a note that says why. Nothing is dropped.
Which organism a quote is about (the smallest thing that works, no model call), in this order:
1. the QUOTE, then the PASSAGE around it (up to 500 characters before the quote to the end of its paragraph, a few hundred after), names the
   target (species, genus, "A. thaliana", a few common names such as "human"): target;
2. else it names another species (an abbreviated binomial such as "E. coli", or "Genus species" that is an NCBI Taxonomy scientific name): other
   (the quote is read first, so "Bifidobacterium infantis galactokinase" is other though the passage also names Arabidopsis);
3. else the PAPER is about the target, because it names the target at least once and at least once per 20,000 characters (measured on the 32 saved
   runs: every paper given for a row names it 1.0 to 17 times per 10,000 characters, except the shikimate review, 0.1, which is a review of the whole
   pathway across bacteria, fungi and plants, and one carnitine paper, 0): target;
4. else the organism cannot be told: unknown.
Other and unknown go to the same check; unknown is counted apart in run["quote_organism"]["counts"]. A step with several quotes is target when any quote is.
A reply that cannot be had (KEGG, UniProt or NCBI down) leaves the step as it was and is counted as `unchecked`. Transports and summary steps are not looked at.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

from ..model import Pathway
from .http import FetchError
from .kegg import organism_code
from .quote_confirm import confirm
from . import sources as S

BEFORE, AFTER, ABOUT, MAX_NAMES = 500, 200, 20000, 6
COMMON = {"homo sapiens": ("human", "humans", "patient", "patients"), "arabidopsis thaliana": ("thale cress", "mouse-ear cress")}
BINOMIAL = re.compile(r"\b[A-Z][a-z]{3,} [a-z]{3,}\b")
ABBREV = re.compile(r"\b[A-Z]\. (?!(?:and|the|for|with|from|that|this|var|was|were|are|has|have|not|but|can|also|these|those|its|et)\b)[a-z]{4,}\b")


def target_terms(organism: str) -> re.Pattern | None:
    """The names that say a text is about the organism: the species, the genus, "A. thaliana" and a few common names."""
    w = organism.casefold().split()
    if not w:
        return None
    terms = {organism.casefold(), w[0], *COMMON.get(organism.casefold(), ())}
    if len(w) > 1:
        terms.add(f"{w[0][0]}. {w[1]}")
    return re.compile(r"(?<![a-z])(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")(?![a-z])", re.I)


def passage(text: str, quote: str) -> str:
    """The text around a quote: BEFORE characters ahead of it to AFTER characters past it, inside its paragraph (a line). The quote alone
    when the text has no such quote (an elided quote is found by its longest part)."""
    q = (quote or "").strip()
    frag = max(re.split(r"\s*(?:\.\.\.|…)\s*", q) or [""], key=len).strip()[:90]
    if not frag or not text:
        return q
    m = re.search(r"\s+".join(re.escape(x) for x in frag.split()), text)
    if m is None:
        return q
    a, b = text.rfind("\n", 0, m.start()) + 1, text.find("\n", m.end())
    return text[max(a, m.start() - BEFORE):min(len(text) if b < 0 else b, m.end() + AFTER)]


def about_target(pat: re.Pattern, title: str, text: str) -> bool:
    """The paper names the target at least once and at least once per ABOUT characters."""
    n = len(pat.findall(title + "\n" + text))
    return n >= 1 and n * ABOUT >= len(text)


def species(f: Any, window: str, memo: dict) -> list[str]:
    """Species the passage names: abbreviated binomials as written, and "Genus species" that is an NCBI Taxonomy scientific name. A genus alone
    is no test ("This" and "Glycine" are genera), and a synonym is missed ("Bifidobacterium infantis" is NCBI's B. longum subsp. infantis)."""
    out = list(dict.fromkeys(ABBREV.findall(window)))
    for name in list(dict.fromkeys(BINOMIAL.findall(window)))[:MAX_NAMES]:
        if name not in memo:
            memo[name] = bool(S.ncbi_taxids(f, name))
        if memo[name]:
            out.append(name)
    return out[:3]


def quote_organism(pw: Pathway, f: Any, texts: dict[str, str]) -> dict:
    """Judge every quoted step, confirm or demote the ones about another organism; always record run["quote_organism"]."""
    rec: dict = {"organism": pw.organism, "counts": {}, "steps": []}
    pw.run["quote_organism"] = rec
    pat = target_terms(pw.organism or "")
    if pat is None:
        pw.note("pathway", "info", "Quote organism check: the run has no organism, so no quoted step was checked.")
        return rec
    counts = {"quoted": 0, "target": 0, "other": 0, "unknown": 0, "confirmed": 0, "demoted": 0, "unchecked": 0}
    rec["counts"] = counts
    try:
        code = organism_code(f, pw.organism)
    except FetchError as e:
        pw.note("pathway", "warn", f"Quote organism check: KEGG could not be reached ({e}), so no quoted step was checked.")
        rec["error"] = str(e)
        return rec
    rec["organism_code"] = code
    titles = {p.id: p.title or "" for p in pw.papers}
    about = {pid: about_target(pat, titles.get(pid, ""), t) for pid, t in texts.items()}
    memo: dict = {}
    for r in list(pw.reactions):
        quotes = [(i, e) for i, e in enumerate(r.evidence) if e.kind == "paper" and e.quote]
        if r.status != "stated" or r.summary_of or not quotes:
            continue
        counts["quoted"] += 1
        try:
            seen, names, target = [(i, e) for i, e in quotes], [], False
            for _, e in seen:
                for w in (e.quote or "", passage(texts.get(e.paper or "", ""), e.quote or "")):
                    if pat.search(w):
                        target = True
                    elif n := species(f, w, memo):
                        names += n
                    else:
                        continue
                    break
                else:
                    target = target or about.get(e.paper or "", False)
            if target:
                counts["target"] += 1
                continue
            names = list(dict.fromkeys(names))
            counts["other" if names else "unknown"] += 1
            ok, how = confirm(pw, f, code, r)
        except FetchError as e:
            counts["unchecked"] += 1
            rec["steps"].append({"step": r.id, "result": "unchecked", "why": str(e)})
            continue
        named = ("paper species: " + ", ".join(names)) if names else "the passage does not name its organism"
        if ok:
            counts["confirmed"] += 1
            text = f"quote organism: {named}; confirmed in {pw.organism}: {how}"
            pw.note(r.id, "info", f"The quote is not about {pw.organism} ({named}); the reaction is confirmed in {pw.organism}: {how}.")
            verdict, res = "pass", "confirmed"
        else:
            counts["demoted"] += 1
            r.status = "possible"
            text = f"quote organism: {named}; not confirmed in {pw.organism}: {how}"
            pw.note(r.id, "warn", f"Made possible: the quote is not about {pw.organism} ({named}) and the reaction is not confirmed in "
                    f"{pw.organism}: {how}. It stays in the data, drawn dashed, and is left out of the SBML.")
            verdict, res = "flag", "demoted"
        i, e = seen[0]
        r.evidence[i] = dataclasses.replace(e, note="; ".join(x for x in (e.note, text) if x))  # a new object: evidence is shared
        pw.add_check("quote_organism", r.id, verdict, "KEGG, UniProt", text)
        rec["steps"].append({"step": r.id, "result": res, "judged": "other" if names else "unknown", "species": names, "how": how})
    pw.note("pathway", "info", "Quote organism check: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f" (target organism {pw.organism}"
            + (f", KEGG {code}" if code else ", no KEGG organism code") + ").")
    return rec
