"""Is the enzyme of a quoted step conserved in the target organism? (job 89; the caller is quote_confirm.confirm.)

Direct proof comes first. quote_confirm tries its own routes 0 to 4, which all show the reaction itself in the target
organism. Only when every one of them fails does the route here run, and it proves something weaker: not that the
reaction is recorded in the target organism, but that the enzyme the source says does it is conserved in it. A step that
passes this way is still the source's step, about the source's species. The caller marks it ``conserved`` so the note,
the SBML and the drawing all say the step passed by conservation, name the source species and name our accession.

(a) A KEGG ortholog group with a gene in the organism. There is no route for it HERE, and that is a finding, not an
    omission: keyed from the step's EC it can never fire, because KEGG derives an organism's EC gene links from the
    same ortholog assignment, so ``link/<code>/ec:`` and ``link/ko/ec:`` then ``link/<code>/ko:`` return genes
    together or not at all (job 89 read 282 EC/organism pairs over ath, osa and dme that have no direct gene: the
    ortholog group had no gene either, 0 of 282). Where the ortholog test does add something is from the KEGG
    REACTION, not the EC, which is where quote_confirm route 2 already runs it (``kegg_parse.ko_genes``): it stands in
    for the EC check when the EC is partial or missing. Adding an EC-keyed copy here would be a rule that adds
    nothing, the fault of ERRORS.md A45.
(b) ``family_route``: a reviewed UniProt entry of the organism's taxon is in the same protein family as the source
    enzyme, the UniProt entry of another taxon that the step carries. A family is wide, so a shared family alone never
    passes: the candidate must share the source enzyme's PANTHER SUBFAMILY (``PTHR12345:SF6``, a functional subfamily,
    not a domain) AND carry a full EC number of the step itself. Even a subfamily spans more than one reaction, so the
    EC that matches is the step's own, never one the two enzymes merely share. Pfam and InterPro domains are never read.

A partial EC ("1.3.1.-") proves nothing and is never used by either route, on either side.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..model import Pathway, Reaction
from .sources import UNIPROT, uniprot_entry
from .sources_more import uniprot_search

FULL_EC = re.compile(r"\d+\.\d+\.\d+\.\d+")
SUBFAMILY = re.compile(r"^PTHR\d+:SF\d+$")
CAND_CAP = 25  # candidates of the family read back, one entry fetch each


def _full(ecs: Any) -> list[str]:
    """Only whole EC numbers, in order, without repeats: a partial EC proves nothing."""
    return [e for e in dict.fromkeys(ecs) if FULL_EC.fullmatch(e or "")]


def _family(f: Any, acc: str) -> tuple[set[str], set[str], list[str]]:
    """(PANTHER subfamily ids, PANTHER family ids, full EC numbers) of UniProt entry ``acc``."""
    d = f.get_json(f"{UNIPROT}/{acc}.json", {"fields": "accession,xref_panther,ec"}) or {}
    sub, fam = set(), set()
    for x in d.get("uniProtKBCrossReferences") or []:
        if x.get("database") == "PANTHER" and (i := x.get("id")):
            (sub if SUBFAMILY.fullmatch(i) else fam).add(i)
    pd = d.get("proteinDescription") or {}
    names = [pd.get("recommendedName") or {}] + (pd.get("alternativeNames") or [])
    return sub, fam, _full(e["value"] for n in names for e in n.get("ecNumbers") or [])


def family_match(sub: set, c_sub: set, want_ec: set, c_ec: Any) -> tuple[str, str]:
    """(the shared PANTHER subfamily, the step EC the candidate carries) when the guard passes, else ("", "").

    Both halves are needed. A shared family is not enough, and neither is a shared subfamily on its own: a subfamily
    still spans more than one reaction, so the EC that matches must be one of the STEP's, never one the two enzymes
    merely share (Arabidopsis arginase P46637 and mouse A2AS89 share EC 3.5.3.1, which says nothing about 3.5.3.7)."""
    shared = sorted(sub & c_sub)
    hit = sorted(set(want_ec) & set(_full(c_ec)))
    return (shared[0], hit[0]) if shared and hit else ("", "")


def source_enzymes(pw: Pathway, f: Any, r: Reaction) -> list[tuple[str, Optional[int]]]:
    """The step's UniProt entries of a taxon that is NOT the target's: the enzymes the source species is the record for."""
    out: list[tuple[str, Optional[int]]] = []
    by = pw.by_id()
    for pid in r.enzymes:
        p = by.get(pid)
        if p is not None and p.uniprot and p.taxon and p.taxon != pw.taxon:
            out.append((p.uniprot, p.taxon))
    for e in r.evidence:
        if e.db == "UniProt" and e.accession and not any(e.accession == a for a, _ in out):
            u = uniprot_entry(f, e.accession)
            if u and u.get("taxon_id") and str(u["taxon_id"]) != str(pw.taxon):
                out.append((e.accession, int(u["taxon_id"])))
    return out


def family_route(pw: Pathway, f: Any, r: Reaction, ecs: list[str]) -> tuple[str, str]:
    """(our accession, why) for a reviewed UniProt entry of the target's taxon in the source enzyme's protein family,
    else ("", ""). The candidate must share the source enzyme's PANTHER subfamily AND carry a full EC number of the
    step itself: a family is wide, and a subfamily alone still spans more than one reaction."""
    if not pw.taxon:
        return "", ""
    want_ec = set(_full(ecs))  # the STEP's own EC numbers, never the source enzyme's other ones: a shared family plus
    # some other EC the two enzymes happen to share would confirm a reaction nobody recorded in the target organism
    # (Arabidopsis arginase P46637 passed EC 3.5.3.7 on the strength of 3.5.3.1 before this was narrowed).
    if not want_ec:
        return "", ""
    for acc, taxon in source_enzymes(pw, f, r):
        sub, fam, _ = _family(f, acc)
        if not sub:
            continue  # no subfamily: the family alone is too wide to prove anything
        seen = {x["accession"] for x in uniprot_search(
            f, f"xref:panther-{sorted(fam or sub)[0].split(':')[0]} AND taxonomy_id:{pw.taxon} AND reviewed:true", CAND_CAP)}
        for cand in sorted(seen)[:CAND_CAP]:
            c_sub, _, c_ec = _family(f, cand)
            shared, ec_hit = family_match(sub, c_sub, want_ec, c_ec)
            if shared:
                return cand, (f"reviewed UniProt entry {cand} of taxon {pw.taxon} is in the same protein family as the "
                              f"source enzyme {acc} (taxon {taxon}): PANTHER subfamily {shared}, EC {ec_hit}")
    return "", ""


def conserved_steps(pw: Pathway) -> dict[str, str]:
    """{step id: the words the SBML and the drawing carry} for every step that passed by conservation (quote_org.py
    wrote the record). The source species is always named, and the words never read as if the source were about us."""
    out: dict[str, str] = {}
    for x in (pw.run.get("quote_organism") or {}).get("steps", []):
        if x.get("by_conservation") and x.get("step"):
            src = ", ".join(x.get("species") or []) or "another species"
            mine = x.get("mine") or ""
            out[x["step"]] = (f"passed by conservation, not recorded in {pw.organism}: source species {src}"
                              + (f"; {pw.organism} {mine}" if mine else ""))
    return out


def conserved(pw: Pathway, f: Any, code: Optional[str], r: Reaction,
              ecs: list[str]) -> tuple[bool, str, str, list[str]]:
    """(passed, why, our accession, what was tried). Route (b); see (a) in the module docstring for why there is no
    second route here. It does not show the reaction in the target organism, only that the enzyme the source names is
    conserved in it. ``code`` is unused for now and kept so a later KEGG-side route needs no signature change."""
    tried: list[str] = []
    acc, why = family_route(pw, f, r, ecs)
    if acc:
        return True, why, f"UniProt {acc}", tried
    tried.append("no reviewed UniProt entry of the target taxon is in the source enzyme's protein subfamily with the same EC")
    return False, "", "", tried
