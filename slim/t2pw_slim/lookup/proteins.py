"""Protein ids from UniProt: gene symbol first, then the protein name, inside the pathway's organism.

Accept rule for a name search (from the old ladder): the best hit scores at least 0.78 and 0.08 more than
the next, or it is reviewed and scores at least 0.74 and 0.06 more. Several close hits fill suggestions.
# from src/t2pw/clean_model/fill/fill.py at 7d6d9dce: _fill_proteins 220-273 (reviewed first, 258-268).
# Name ladder trimmed from src/t2pw/mapping/map_ids.py:5236-5530 to its two query forms
#   '(protein_name:"N" OR gene:"N") AND taxonomy_id:T' and '"N" AND taxonomy_id:T' (ORCH-762: no
#   organism-free query), with the generic-word guard from _is_generic_query_name.
# The entry parse is lookup/sources.uniprot_entry (from clean_model/fill/sources.py:34-65).
"""
from __future__ import annotations

import difflib
import re
from typing import Any, Optional

from ..model import Evidence, Pathway, Protein
from . import abbrev
from . import sources as S
from . import sources_more as M
from .http import FetchError

ACC = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$")
CLASSY = re.compile(r"\b(family|superfamily|class|classes|group|receptors|channels|subunits|enzymes)\b", re.I)
EC_NAME = re.compile(r"^(EC\s*)?\d+\.[\d-]+\.[\d-]+\.[\d-]+$", re.I)
FULL_EC = re.compile(r"^\d+\.\d+\.\d+\.\d+$")
GENERIC = {"enzyme", "protein", "operon", "complex", "factor", "gene", "the", "of", "and", "a", "activity", "system"}
ACCEPT, LEAD = 0.78, 0.08
ACCEPT_REVIEWED, LEAD_REVIEWED = 0.74, 0.06


def _norm(s: str) -> str:
    s = s.casefold().replace("-", " ").replace("/", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s)).strip()


def score(query: str, hit: dict[str, Any]) -> float:
    q = _norm(query)
    names = [hit.get("protein_name") or ""] + hit.get("synonyms", []) + hit.get("gene_names", []) \
        + hit.get("gene_synonyms", [])
    best = 0.0
    for n in names:
        n2 = _norm(n)
        if not n2:
            continue
        if n2 == q:
            return 1.0
        best = max(best, difflib.SequenceMatcher(None, q, n2).ratio())
    return round(best, 4)


def generic(name: str) -> bool:
    words = [w for w in _norm(name).split() if w]
    return not words or all(w in GENERIC for w in words)


def pick(query: str, hits: list[dict[str, Any]]) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    """(the accepted hit or None, ranked hits)."""
    ranked = sorted(({**h, "score": score(query, h)} for h in hits), key=lambda h: (-h["score"], not h["reviewed"]))
    if not ranked:
        return None, []
    top = ranked[0]
    nxt = ranked[1]["score"] if len(ranked) > 1 else 0.0
    if top["score"] >= ACCEPT and top["score"] - nxt >= LEAD:
        return top, ranked
    if top["reviewed"] and top["score"] >= ACCEPT_REVIEWED and top["score"] - nxt >= LEAD_REVIEWED:
        return top, ranked
    return None, ranked


def _apply_entry(pw: Pathway, p: Protein, e: dict[str, Any], how: str) -> None:
    p.uniprot = e["accession"]
    p.evidence.append(Evidence(kind="db", db="UniProt", accession=e["accession"], note=how))
    if e.get("gene_names") and not p.gene:
        p.gene = e["gene_names"][0]
    for ec in e.get("ec_numbers") or []:
        if ec not in p.ec:
            p.ec.append(ec)
    if e.get("taxon_id"):
        try:
            p.taxon = int(e["taxon_id"])
        except ValueError:
            pass
    for x in [e.get("protein_name")] + (e.get("synonyms") or [])[:6]:
        if x and x != p.name and x not in p.suggestions:
            p.evidence.append(Evidence(kind="db", db="UniProt", accession=e["accession"], note=f"also called {x}"))
            break


def _xrefs(f: Any, p: Protein) -> None:
    """DrugBank and NCBI Gene from the full entry."""
    d = f.get_json(f"{S.UNIPROT}/{p.uniprot}.json")
    for x in (d or {}).get("uniProtKBCrossReferences") or []:
        if x.get("database") == "DrugBank" and not p.drugbank:
            p.drugbank = x.get("id")
        if x.get("database") == "GeneID" and not p.ncbi_gene:
            p.ncbi_gene = x.get("id")


def long_name(p: Protein, table: dict[str, str]) -> Optional[str]:
    """The protein's full name: its own name unless that is a short form, else the paper's expansion of it.
    An EC string used as a name is not a name: no UniProt entry is called that."""
    if EC_NAME.match(p.name):
        return None
    if not abbrev.looks_abbrev(p.name):
        return p.name
    return abbrev.expand(p.name, table)


def _fits(pw: Pathway, p: Protein, e: dict[str, Any], via: str, long: Optional[str]) -> bool:
    """A hit found through a short name (a gene symbol or an abbreviation) must fit the protein's full name, so
    "SPS" for sucrose-phosphate synthase does not become solanesyl diphosphate synthase. With no full name the
    short name must equal the entry's own gene name or protein name, not just an alias."""
    names = [e.get("protein_name")] + (e.get("synonyms") or [])
    if long:
        ok = abbrev.fit(long, names) >= abbrev.FIT
    elif EC_NAME.match(p.name):  # a protein named by its EC number fits an entry that holds it
        ecs = [x for x in p.ec if FULL_EC.match(x)]
        ok = bool(ecs) and all(x in (e.get("ec_numbers") or []) for x in ecs)
    else:
        keys = {abbrev.key(via), abbrev.key(abbrev.bare(via))}
        own = (e.get("gene_names") or []) + [e.get("protein_name")]  # not aliases: aliases are where collisions live
        ok = any(abbrev.key(n or "") in keys for n in own)
    if not ok:
        p.suggestions = list(dict.fromkeys(p.suggestions + [e["accession"]]))
        pw.note(p.id, "info", f'UniProt {e["accession"]} ({e.get("protein_name")}) matches the short name "{via}" '
                              f'but not "{long or p.name}"; kept as a suggestion.')
    return ok


def _ec_hits(pw: Pathway, p: Protein, f: Any) -> list[dict[str, Any]]:
    """Reviewed entries of the organism that UniProt lists for the protein's first full EC (an entry may hold the EC
    in a part of its name that the parse does not read, so the list is counted as UniProt gives it)."""
    ecs = [x for x in p.ec if FULL_EC.match(x)]
    if not ecs or not pw.taxon:
        return []
    hits = M.uniprot_search(f, f"(ec:{ecs[0]}) AND (taxonomy_id:{pw.taxon}) AND (reviewed:true)", size=10)
    return [h for h in hits if h["reviewed"]]


def find_one(pw: Pathway, p: Protein, f: Any, table: Optional[dict[str, str]] = None) -> None:
    """A protein with a gene symbol goes through the gene and name routes first; the EC route runs when they leave no
    accession. One reviewed entry for the EC is the enzyme. Several are paralogs: none is picked, they become
    suggestions."""
    if p.gene:
        _find(pw, p, f, table)
        if p.uniprot:
            return
    hits = [] if p.uniprot or p.members or CLASSY.search(p.name) else _ec_hits(pw, p, f)
    if len(hits) == 1:
        e = S.uniprot_entry(f, hits[0]["accession"])
        if e and all(x in e["ec_numbers"] for x in p.ec if FULL_EC.match(x)):  # the entry holds every EC asked
            _apply_entry(pw, p, e, "its EC in organism")
            _xrefs(f, p)
            return
    if not p.gene:
        _find(pw, p, f, table)
    if len(hits) > 1 and not p.uniprot:
        p.suggestions = list(dict.fromkeys(p.suggestions + [h["accession"] for h in hits[:5]]))
        pw.note(p.id, "info", f"UniProt has {len(hits)} reviewed entries with the EC; none is picked.")


def _find(pw: Pathway, p: Protein, f: Any, table: Optional[dict[str, str]] = None) -> None:
    long = long_name(p, table or {})
    if long and long != p.name:
        pw.note(p.id, "info", f'The paper defines "{p.name}" as "{long}".')
    if p.uniprot and ACC.match(p.uniprot):
        e = S.uniprot_entry(f, p.uniprot)
        if e:
            _apply_entry(pw, p, e, "accession")
            _xrefs(f, p)
        return
    if not pw.taxon or CLASSY.search(p.name) or p.members:
        return
    if p.gene and re.match(r"^[A-Za-z0-9_.\-]+$", p.gene):
        cands = sorted(S.uniprot_by_gene(f, p.gene, pw.taxon), key=lambda x: not x["reviewed"])
        reviewed = [c for c in cands if c["reviewed"]]
        if len(cands) == 1 or len(reviewed) == 1:
            e = S.uniprot_entry(f, (reviewed or cands)[0]["accession"])
            if e and _fits(pw, p, e, p.gene, long):
                _apply_entry(pw, p, e, "gene symbol in organism")
                _xrefs(f, p)
                return
        if cands:
            p.suggestions = list(dict.fromkeys(p.suggestions + [c["accession"] for c in cands[:5]]))
    names = [p.name] + ([long] if long and long != p.name else []) + ([p.gene] if p.gene else [])
    for name in dict.fromkeys(names):
        if generic(name):
            continue
        short = abbrev.looks_abbrev(name)
        for q in (f'(protein_name:"{name}" OR gene:"{name}") AND taxonomy_id:{pw.taxon}',
                  f'"{name}" AND taxonomy_id:{pw.taxon}'):
            hits = M.uniprot_search(f, q, size=10)
            top, ranked = pick(name, hits)
            if top and short and not _fits(pw, p, top, name, long):
                top = None
                break  # the next query form for a short name only finds looser matches
            if top:
                e = S.uniprot_entry(f, top["accession"]) or top
                _apply_entry(pw, p, e, f"name search, score {top['score']}")
                if e is not top:
                    _xrefs(f, p)
                return
            close = [h["accession"] for h in ranked[:5] if h["score"] >= ACCEPT_REVIEWED]
            if close:
                p.suggestions = list(dict.fromkeys(p.suggestions + close))
                pw.note(p.id, "info", f'UniProt has several close matches for "{name}"; they are kept as suggestions.')
                return


def fill_proteins(pw: Pathway, f: Any, table: Optional[dict[str, str]] = None) -> dict[str, str]:
    status: dict[str, str] = {}
    for p in pw.proteins:
        if status.get("uniprot", "").startswith("not reached"):
            pw.add_check("uniprot_lookup", p.id, "unknown", "uniprot", "UniProt could not be reached")
            continue
        try:
            find_one(pw, p, f, table)
            status.setdefault("uniprot", "answered")
        except FetchError as e:
            status["uniprot"] = f"not reached: {e}"
            pw.add_check("uniprot_lookup", p.id, "unknown", "uniprot", "UniProt could not be reached")
            continue  # not asked, so no "no entry was found" note
        if not p.uniprot and not p.suggestions and pw.taxon:
            pw.note(p.id, "info", f'No UniProt entry was found for "{p.name}" in taxon {pw.taxon}. It is kept by name.')
        elif not p.uniprot and not pw.taxon and not status.get("uniprot", "").startswith("not reached"):
            pw.add_check("uniprot_lookup", p.id, "unknown", "uniprot", "not searched: the organism has no taxon id")
    if not pw.taxon and status.get("uniprot") == "answered":
        status["uniprot"] = "skipped: no taxon id"
    return status
