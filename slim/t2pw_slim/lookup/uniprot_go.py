"""The organism's reviewed enzymes of one GO biological process, with their Rhea reactions (job 86).

A tool of the search loop (llm/agent_tools.Tools.go), never a frame: it adds no step. QuickGO finds the process by name;
one UniProt request then gives gene, protein, EC, Rhea id and the equation in compound names. UniProt's ``go:`` includes
the child processes and ``taxonomy_id:`` the organism's strains.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from . import sources as S

QUICKGO = "https://www.ebi.ac.uk/QuickGO/services/ontology/go/"
GO_ID = re.compile(r"GO:\d{7}")
CHOICES = 6
SIZE = 500  # UniProt's largest page; a process with more entries is too broad to list
NOT_METABOLIC = re.compile(r"\b(regulation|response|(?<!electron )transport|import|export|peptidyl|homeostasis)\b")
DIRECTIONS = ((r"bio ?synthe(?:sis|tic process)|synthesis", "make"), (r"degradation|catabolism|catabolic process", "break"),
              (r"metabolism|metabolic process", "turnover"))
COEF = re.compile(r"^(?:\d+|n|\(n[+-]\d+\))\s+")


def key(name: str) -> str:
    """A process or pathway name folded for comparison: "Proline Degradation" is "L-proline catabolic process"."""
    s = " ".join(name.casefold().split())
    for pattern, word in DIRECTIONS:
        s = re.sub(rf"\b(?:{pattern})\b", word, s)
    s = re.sub(r"\bl-|\b(?:pathway|i{1,3}|iv)\b", "", s)  # never "d-": a D- acid is another molecule
    return " ".join(s.split())


def choose(query: str, results: list[dict]) -> tuple[Optional[dict], list[dict]]:
    """(the one process whose name is the query's, or None; the first processes in QuickGO's own order). A near name is only a choice."""
    found = [r for r in results if r.get("aspect") == "biological_process" and not r.get("isObsolete")
             and not NOT_METABOLIC.search(r.get("name") or "")]
    exact = [r for r in found if key(r["name"]) == key(query)]
    return (exact[0] if len(exact) == 1 else None), found[:CHOICES]


def search(f: Any, query: str) -> list[dict]:
    d = f.get_json(QUICKGO + "search", {"query": query, "limit": 50})
    return (d or {}).get("results") or []


def term(f: Any, go_id: str) -> Optional[dict]:
    d = f.get_json(QUICKGO + "terms/" + go_id)
    return next(iter((d or {}).get("results") or []), None)


def entries(f: Any, go_id: str, taxon: Any) -> list[dict]:
    """The reviewed UniProt entries of the taxon and its strains that carry the process or a child of it."""
    d = f.get_json(f"{S.UNIPROT}/search", {"query": f"go:{go_id[3:]} AND taxonomy_id:{taxon} AND reviewed:true",
                                             "fields": "accession,gene_names,protein_name,ec,cc_catalytic_activity",
                                             "format": "json", "size": SIZE})
    return (d or {}).get("results") or []


def on_pathway(f: Any, subjects: list[str], taxon: Any) -> list[dict]:
    """The reviewed UniProt entries of the taxon and its strains whose pathway line holds one of the subjects (job 98)."""
    q = " OR ".join('cc_pathway:"%s"' % s.replace('"', "") for s in subjects)
    d = f.get_json(f"{S.UNIPROT}/search", {"query": f"({q}) AND taxonomy_id:{taxon} AND reviewed:true",
                                             "fields": "accession,gene_names,protein_name,cc_pathway,cc_catalytic_activity",
                                             "format": "json", "size": SIZE})
    return (d or {}).get("results") or []


def reactions(found: list[dict]) -> tuple[list[dict], list[str], int]:
    """(one record per Rhea id: {id, genes, protein, ec, equation, left, right, turned}, the genes whose entry gives no Rhea
    reaction, the number of genes). Entries of several strains count once. Each enzyme's first reaction comes before any enzyme's second, so a cut list keeps the most enzymes; changes
    to a protein come last. A transport ("(in)", "(out)") is left out: the loop writes reactions, so it would read as a conversion.
    The equation keeps Rhea's written order, which is no direction."""
    out: dict[str, dict] = {}
    bare: list[str] = []
    for e in found:
        gene = next((g["geneName"]["value"] for g in e.get("genes") or [] if g.get("geneName")), e.get("primaryAccession", "?"))
        pd = e.get("proteinDescription") or {}
        protein = ((pd.get("recommendedName") or {}).get("fullName") or {}).get("value", "")
        had = False
        for c in e.get("comments") or []:
            rx = c.get("reaction") or {}
            rhea = next((x["id"] for x in rx.get("reactionCrossReferences") or [] if x.get("database") == "Rhea"), None)
            if not rhea or not rx.get("name") or "(in)" in rx["name"] or "(out)" in rx["name"]:
                continue
            had = True
            if rhea in out:
                if gene not in out[rhea]["genes"]:
                    out[rhea]["genes"].append(gene)
                continue
            left, _, right = rx["name"].partition(" = ")
            ways = {x.get("directionType") for x in c.get("physiologicalReactions") or []}
            sides = [[COEF.sub("", x.strip()) for x in half.split(" + ") if x.strip()] for half in (left, right)]
            out[rhea] = {"id": rhea, "genes": [gene], "protein": protein, "ec": rx.get("ecNumber") or "-",
                         "equation": rx["name"], "left": sides[0], "right": sides[1],
                         "turned": ways == {"right-to-left"} if len(ways) == 1 else None}
        if not had:
            bare.append(gene)
    nth: dict[str, int] = {}
    order: list[tuple] = []
    for r in out.values():
        order.append(("-[protein]" in r["equation"], nth.setdefault(r["genes"][0], 0), len(order), r))
        nth[r["genes"][0]] += 1
    with_one = {g for r in out.values() for g in r["genes"]}
    bare = [g for g in dict.fromkeys(bare) if g not in with_one]
    return [x[-1] for x in sorted(order, key=lambda x: x[:3])], bare, len(with_one) + len(bare)
