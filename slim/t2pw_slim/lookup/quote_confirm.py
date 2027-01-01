"""Is a quoted reaction confirmed in the target organism? (job 35, ERRORS.md A21; the caller is quote_org.py.)

``confirm`` returns (True, what confirmed it) or (False, what was tried). Any one of these confirms, in this order, and each reuses the existing check:
0. what the step already carries: a KEGG reaction accession (its EC or ortholog has a gene in the organism, as in 2.), or an enzyme matched
   exactly to a UniProt entry of the organism's taxon (``rhea_ec.ec_source``);
1. an EC number of the step (its own, a trusted enzyme's (rhea_ec.ec_source), or its Rhea record's) has a gene in the organism (``kegg.genes``,
   the KEGG organism code from ``kegg.organism_code``);
2. a KEGG reaction found by the step's compounds (``kegg_link.links``: a reaction linked to every main compound, with the inputs on one side of its
   EQUATION and the outputs on the other, either way round) has an EC with a gene, or an ortholog with a gene (``kegg_parse.ko_genes``);
2b. when no single KEGG reaction fits, a chain of 2 or 3 KEGG reactions, written forward, that ends in a main output, in which EVERY reaction has a gene
   or ortholog in the organism and every main substrate of every reaction is a main input of the step or a product of an earlier reaction of the chain
   (IPP + DMAPP -> GGPP is R01658, R02003, R02061 with DMAPP + IPP -> GPP first). A co-substrate the step does not have (2-oxoglutarate
   in a transamination) therefore ends the chain, and the first reaction must use a main input. Rule 2 instead needs an input and an
   output of the step to be one of the reaction's RCLASS main pairs (``_paired``);
3. a reviewed UniProt entry of the organism's taxon has the step's Rhea reaction or one of its EC numbers (``sources_more.uniprot_search``);
4. only for a KEGG reaction that lists no EC and no ortholog (nothing to test a gene against, R03195): it sits on a KEGG map the organism has
   (``link/pathway/rn:`` and ``list/pathway/<code>``; the overview maps 01100 to 01399 do not count, every organism has them).
The direction of the step is not looked at. A FetchError goes to the caller, which leaves the step as it was.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..model import Pathway, Reaction
from ..vendor.currency import family, is_currency, pair_group
from .kegg import MAX_GENES, _get, entries, genes
from .kegg_hold import NEVER_SOLID, unchemical
from .kegg_link import PAIR, links
from .kegg_split import CARRIERS, MAX_RN, _graph_sides
from .kegg_parse import equation
from .kegg_parse import ko_genes
from .kegg_solid import _kegg_ids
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


def _paired(e: dict, ins: set, outs: set) -> bool:
    """True when an input and an output of the step are one of the reaction's RCLASS main pairs (kegg_split reads the same lines): a
    transamination pairs 2-oxoglutarate with glutamate only, so 2-oxoglutarate -> another keto acid is no match. A co-substrate the paper
    leaves out (5-methyl-THF for homocysteine -> methionine) does not matter here."""
    return any((x in ins and y in outs) or (y in ins and x in outs) for ln in e.get("RCLASS", []) for x, y in PAIR.findall(ln))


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
    return {rid: e for rid, e in keep.items() if _paired(e, ins, outs)}


def _genes_of(f: Any, code: str, rn: dict, order: Optional[list] = None) -> tuple[str, str]:
    """(the reaction, what a gene of the organism for its EC or an ortholog) for the first reaction of ``rn`` ({id: entry}; ``order``: these of them, in this order) that has one."""
    by_ec = {rid: [x for ln in e.get("ENZYME", []) for x in ln.split() if FULL_EC.fullmatch(x)] for rid, e in rn.items()}
    gene = genes(f, code, sorted({x for v in by_ec.values() for x in v})) if any(by_ec.values()) else {}
    ko, has = ko_genes(f, code, sorted(rn))
    for rid in rn if order is None else order:
        hit = [(x, gene[x]) for x in by_ec[rid] if gene.get(x)]
        if hit:
            return rid, f"{code} has genes for EC {hit[0][0]}: {', '.join(hit[0][1])}"
        kg = [g for k in ko.get(rid, []) for g in has.get(k, [])][:MAX_GENES]
        if kg:
            return rid, f"{code} has genes for its orthologs: {', '.join(kg)}"
    return "", ""


def _given(pw: Pathway, f: Any, code: Optional[str], r: Reaction) -> str:
    """What the step already carries that confirms it in the organism, or "" (see 0. above)."""
    rids = [e.accession for e in r.evidence if e.db == "KEGG" and re.fullmatch(r"R\d{5}", e.accession or "")]
    if code and rids:
        rid, why = _genes_of(f, code, entries(f, "rn", rids))
        if rid:
            return f"the step carries KEGG reaction {rid}; KEGG {why}"
    for pid in r.enzymes:
        p = pw.by_id().get(pid)
        if p is not None and p.uniprot and p.taxon == pw.taxon and (ec_source(p) or "").startswith("UniProt"):
            return f"its enzyme {p.name} is UniProt entry {p.uniprot} of taxon {pw.taxon} ({ec_source(p)})"
    return ""


def _no_id(pw: Pathway, r: Reaction) -> str:
    """The main compounds of the step that have no KEGG compound id, "" when none."""
    cs = [c for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) is not None and not c.side and not is_currency(c.name, kegg=c.kegg)]
    return ", ".join(dict.fromkeys(c.name for c in cs if not (c.kegg and c.kegg[0] in "CG")))


def _untrusted(pw: Pathway, r: Reaction) -> str:
    """Why an enzyme's EC numbers were left out of ``_ecs``: a UniProt name match that is not exact (rhea_ec.ec_source), "" when none."""
    for pid in r.enzymes:
        p = pw.by_id().get(pid)
        if p is not None and p.ec and not ec_source(p):
            up = next((e for e in p.evidence if e.db == "UniProt" and not (e.note or "").startswith("also called")), None)
            return f"the enzyme's EC numbers are not trusted (UniProt name match, {(up.note if up else '') or 'not exact'})"
    return ""


def _chain(pw: Pathway, f: Any, code: str, r: Reaction) -> str:
    """A chain of 2 or 3 KEGG reactions ending in a main output of the step, every reaction with a gene in the organism, or "". Each reaction is
    fed by the step's main inputs and the products of the reactions before it, and uses a product of the one before."""
    (_, ins), (_, outs) = _kegg_ids(pw, r.inputs), _kegg_ids(pw, r.outputs)
    if not ins or not outs:
        return ""
    cur: dict[str, bool] = {}

    def main(side: set) -> set:
        return {c for c in side if c not in CARRIERS and not cur.setdefault(c, is_currency("", kegg=c))}

    lk = links(f, sorted(ins | outs))
    share = MAX_RN // len(ins | outs)  # one pool of at most MAX_RN reactions, an equal share to each compound (a hub such as GTP must not crowd out the rest)
    rn = entries(f, "rn", sorted({rid for x in ins | outs for rid in sorted(k for k, cs in lk.items() if x in cs)[:share]}))
    sides = {rid: _graph_sides(e) for rid, e in rn.items()}
    need = {c for lf, rt in sides.values() if rt & outs for c in main(lf)} - ins - outs
    if need:  # what the last reaction wants that the step does not have: what makes it (the middle of a chain of 3), again at most MAX_RN
        rn.update(entries(f, "rn", sorted(set(links(f, sorted(need))) - set(rn))[:MAX_RN]))
        sides = {rid: _graph_sides(e) for rid, e in rn.items()}
    mains = {rid: (main(lf), main(rt)) for rid, (lf, rt) in sides.items()}
    found: list[list[str]] = []

    def walk(chain: list[str], have: set, made: set) -> None:
        for rid, (lf, rt) in sorted(sides.items()):
            ml, mr = mains[rid]
            if rid in chain or not ml <= have or not (ml & made if chain else lf & ins):  # fed, and it uses an input (``ins`` holds no currency) or the product before it
                continue
            new = mr - have
            if not new:
                continue
            if chain and rt & outs:
                found.append(chain + [rid])
            elif len(chain) < 2:
                walk(chain + [rid], have | new, new)

    walk([], set(ins), set())
    for ch in sorted(found, key=lambda c: (len(c), c))[:20]:
        got = [_genes_of(f, code, {rid: rn[rid]}) for rid in ch]
        if all(g[0] for g in got):
            return "KEGG chain " + ", ".join(f"{rid} ({code} {why.split(' has ', 1)[-1]})" for rid, (_, why) in zip(ch, got))
    return ""


def _backwards(e: dict, outs: set) -> bool:
    """The step's products are on the side the enzyme class consumes: KEGG's side that holds them, currency and all, has water and the
    reaction is a hydrolase's, or oxygen and it is an oxidase's or oxygenase's (kegg_hold.unchemical, job 56)."""
    return unchemical(next(s for s in _sides(e) if outs <= s), set(" ".join(e.get("ENZYME", [])).split()))


def _sides(e: dict) -> list[set]:
    return [{c for c, _ in s} for s in equation(" ".join(e.get("EQUATION", [])))]


def _contradicts(pw: Pathway, r: Reaction, e: dict) -> bool:
    """The step writes a cofactor pair (NAD, adenylate ...; vendor.currency, as build/rejoin.py reads it) that the record does not have.
    A cofactor the step leaves out says nothing."""
    mine = {g for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) is not None and (g := pair_group(family(c.name, kegg=c.kegg)))}
    return not mine <= {pair_group(family(kegg=k)) for s in _sides(e) for k in s}


def one_reaction(pw: Pathway, f: Any, code: str, r: Reaction) -> tuple[str, str, bool]:
    """(KEGG reaction, its genes in the organism, KEGG writes it the other way round) when ONE reaction is the step (job 129), else
    ("", "", False). Every main compound has a KEGG id of its own, so none is left out of the comparison and no two are read as one. Not
    a held reaction, one with other cofactor pairs than the step's, or one the step runs against its enzyme class. A record KEGG writes
    the step's way goes first; KEGG's equation marks none one-way, so one written the other way still counts, and the line says so."""
    sides = [_kegg_ids(pw, r.inputs), _kegg_ids(pw, r.outputs)]
    if any(len(ours) != len(ids) for ours, ids in sides) or sides[0][1] & sides[1][1]:
        return "", "", False
    rxn = _reactions(pw, f, r)
    against = {k: not sides[0][1] <= _sides(e)[0] for k, e in rxn.items()}
    ok = [k for k, e in rxn.items() if k not in NEVER_SOLID and not _backwards(e, sides[1][1]) and not _contradicts(pw, r, e)]
    rid, why = _genes_of(f, code, rxn, sorted(ok, key=against.get))  # one lookup for all, then the step's own direction first
    return rid, why, against.get(rid, False)


def single_hit(ko: dict, has: dict) -> tuple[str, str, list[str]]:
    """(reaction, KO, genes) of the one reaction of ``ko`` ({reaction: KOs}) that has a KO with genes in ``has`` ({KO: genes}); ("", "", []) when none or several."""
    hit = [(rid, k, has[k]) for rid in sorted(ko) for k in ko[rid] if has.get(k)]
    return hit[0] if len({h[0] for h in hit}) == 1 else ("", "", [])


def ec_reaction(pw: Pathway, f: Any, code: str, r: Reaction) -> tuple[str, str, list[str]]:
    """(KEGG reaction, its KO, the organism's genes for that KO) when the step's complete EC numbers (its own, else its enzyme's) lead to ONE
    KEGG reaction whose KO has a gene of this organism (job 429), else ("", "", []). The reaction must link to every main compound of the
    step that has a KEGG id (one that has none is skipped); two reactions with a gene are an ambiguity, so neither is taken. No homology."""
    ecs = [e for e in r.ec if FULL_EC.fullmatch(e)] or _ecs(pw, f, r)
    ids = _kegg_ids(pw, r.inputs)[1] | _kegg_ids(pw, r.outputs)[1]
    cand = set().union(*links(f, sorted(ecs), "ec").values()) - NEVER_SOLID.keys() if ecs else set()
    if cand and ids:
        cand = {rid for rid, cs in links(f, sorted(ids)).items() if cs >= ids} & cand
    return single_hit(*ko_genes(f, code, sorted(cand))) if cand else ("", "", [])


def confirm(pw: Pathway, f: Any, code: Optional[str], r: Reaction) -> tuple[bool, str]:
    tried: list[str] = []
    if given := _given(pw, f, code, r):
        return True, given
    ecs = _ecs(pw, f, r)
    if code and ecs:
        got = {e: g for e, g in genes(f, code, ecs).items() if g}
        if got:
            e, g = next(iter(got.items()))
            return True, f"KEGG {code} has genes for EC {e}: {', '.join(g)}"
        tried.append(f"{code} has no gene for EC {' '.join(ecs)}")
    elif not ecs:
        tried.append(_untrusted(pw, r) or "no EC number is known for the step")
    rxn = _reactions(pw, f, r) if code else {}
    by_ec: dict[str, list[str]] = {}
    ko: dict[str, list[str]] = {}
    missing = _no_id(pw, r)
    if not code:
        tried.append("not checked against KEGG: no KEGG organism code")
    elif not rxn:
        tried.append(("not checked against KEGG by compounds: no KEGG id for " + missing) if missing else
                     "KEGG has no reaction with these compounds on its two sides")
    if code and not rxn and (chain := _chain(pw, f, code, r)):
        return True, chain
    if rxn:
        by_ec = {rid: [x for ln in e.get("ENZYME", []) for x in ln.split() if FULL_EC.fullmatch(x)] for rid, e in rxn.items()}
        rid, why = _genes_of(f, code, rxn)
        if rid:
            return True, f"KEGG reaction {rid}, {why}"
        ko, _ = ko_genes(f, code, sorted(rxn))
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
            if n.isdigit() and not 1100 <= int(n) < 1400 and n in mine:
                return True, f"KEGG reaction {rid.removeprefix('rn:')} lists no EC or ortholog and sits on map {n}, which {code} has ({code}{n})"
        tried.append("its KEGG reaction lists no EC or ortholog and sits on no map of the organism")
    return False, "; ".join(tried) or "nothing to check it against"
