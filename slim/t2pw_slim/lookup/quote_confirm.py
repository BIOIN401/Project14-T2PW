"""Is a quoted reaction confirmed in the target organism? (job 35, ERRORS.md A21; the caller is quote_org.py.)

``confirm`` returns (True, what confirmed it) or (False, what was tried). Any one of these confirms, in this order, and each reuses the existing check:
1. an EC number of the step (its own, a trusted enzyme's (rhea_ec.ec_source), or its Rhea record's) has a gene in the organism (``kegg.genes``,
   the KEGG organism code from ``kegg.organism_code``);
2. a KEGG reaction found by the step's compounds (``kegg_link.links``: a reaction linked to every main compound, with the inputs on one side of its
   EQUATION and the outputs on the other, either way round) has an EC with a gene, or an ortholog with a gene (``kegg_promote.ko_genes``);
3. a reviewed UniProt entry of the organism's taxon has the step's Rhea reaction or one of its EC numbers (``sources_more.uniprot_search``);
4. only for a KEGG reaction that lists no EC and no ortholog (nothing to test a gene against, R03195): it sits on a KEGG map the organism has
   (``link/pathway/rn:`` and ``list/pathway/<code>``; the overview maps 011xx to 013xx do not count, every organism has them).
The direction of the step is not looked at. A FetchError goes to the caller, which leaves the step as it was.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..model import Pathway, Reaction
from .kegg import MAX_GENES, _get, entries, genes
from .kegg_link import links
from .kegg_parse import equation
from .kegg_promote import _kegg_ids, ko_genes
from .rhea_ec import ec_source
from .sources_more import uniprot_search

FULL_EC = re.compile(r"\d+\.\d+\.\d+\.\d+")


def _ecs(pw: Pathway, f: Any, r: Reaction) -> list[str]:
    out = list(r.ec)
    for pid in r.enzymes:
        p = pw.by_id().get(pid)
        if p is not None and ec_source(p):
            out += p.ec
    if r.rhea:  # the Rhea record's own EC column, as llm/agent_tools.Tools does it
        from ..llm.agent_tools import Tools
        out += Tools(pw, f, None)._ecs(r.rhea)
    return [e for e in dict.fromkeys(out) if FULL_EC.fullmatch(e)]


def _reactions(pw: Pathway, f: Any, r: Reaction) -> dict[str, dict]:
    """The KEGG reactions that have the step's main inputs on one side and main outputs on the other: {id: entry}."""
    (_, ins), (_, outs) = _kegg_ids(pw, r.inputs), _kegg_ids(pw, r.outputs)
    if not ins or not outs:
        return {}
    ids = ins | outs
    rids = sorted(rid for rid, cs in links(f, sorted(ids)).items() if cs >= ids)
    rn = entries(f, "rn", rids)
    keep = {}
    for rid, e in rn.items():
        lf, rt = ({c for c, _ in s} for s in equation(" ".join(e.get("EQUATION", []))))
        if (ins <= lf and outs <= rt) or (ins <= rt and outs <= lf):
            keep[rid] = e
    return keep


def confirm(pw: Pathway, f: Any, code: Optional[str], r: Reaction) -> tuple[bool, str]:
    tried: list[str] = []
    ecs = _ecs(pw, f, r)
    if code and ecs:
        got = {e: g for e, g in genes(f, code, ecs).items() if g}
        if got:
            e, g = next(iter(got.items()))
            return True, f"KEGG {code} has genes for EC {e}: {', '.join(g)}"
        tried.append(f"{code} has no gene for EC {' '.join(ecs)}")
    elif not ecs:
        tried.append("no EC number is known for the step")
    rxn = _reactions(pw, f, r) if code else {}
    by_ec: dict[str, list[str]] = {}
    ko: dict[str, list[str]] = {}
    if code and not rxn:
        tried.append("KEGG has no reaction with these compounds on its two sides")
    if rxn:
        by_ec = {rid: [x for ln in e.get("ENZYME", []) for x in ln.split() if FULL_EC.fullmatch(x)] for rid, e in rxn.items()}
        gene = genes(f, code, sorted({x for v in by_ec.values() for x in v})) if any(by_ec.values()) else {}
        ko, has = ko_genes(f, code, sorted(rxn))
        for rid in rxn:
            hit = [(x, gene[x]) for x in by_ec[rid] if gene.get(x)]
            if hit:
                return True, f"KEGG reaction {rid}, {code} has genes for EC {hit[0][0]}: {', '.join(hit[0][1])}"
            kg = [g for k in ko.get(rid, []) for g in has.get(k, [])][:MAX_GENES]
            if kg:
                return True, f"KEGG reaction {rid}, {code} has genes for its orthologs: {', '.join(kg)}"
        tried.append(f"KEGG reaction {', '.join(sorted(rxn))} has no gene in {code}")
    taxon = pw.taxon
    if taxon:
        for q in ([f"rhea:{r.rhea.split(':')[-1]}"] if r.rhea else []) + [f"ec:{e}" for e in ecs]:
            hit = uniprot_search(f, f"{q} AND taxonomy_id:{taxon} AND reviewed:true", 1)
            if hit:
                return True, f"reviewed UniProt entry {hit[0]['accession']} ({hit[0]['organism']}) has {q}"
        if r.rhea or ecs:
            tried.append(f"no reviewed UniProt entry of taxon {taxon} has " + ("Rhea " + r.rhea if r.rhea else "its EC number"))
    bare = [rid for rid in rxn if not by_ec.get(rid) and not ko.get(rid)]
    if bare:  # nothing to test a gene against: the organism's own map is the only evidence there is
        mine = {ln.split("\t")[0].removeprefix(code) for ln in _get(f, "list/pathway/" + code).splitlines() if ln}
        for ln in _get(f, "link/pathway/" + "+".join("rn:" + x for x in bare)).splitlines():
            rid, _, m = ln.partition("\t")
            n = m.removeprefix("path:map")
            if n.isdigit() and int(n) < 1000 and n in mine:
                return True, f"KEGG reaction {rid.removeprefix('rn:')} lists no EC or ortholog and sits on map {n}, which {code} has ({code}{n})"
        tried.append("its KEGG reaction lists no EC or ortholog and sits on no map of the organism")
    return False, "; ".join(tried) or "nothing to check it against"
