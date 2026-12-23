"""Optional (SLIM_EXTEND=on): possible extra steps from Reactome next to the paper's steps.

Added steps get status "possible": drawn dashed, left out of SBML, never mixed with stated steps.
Only a Reactome reaction that shares a main compound with the paper's steps and is not already there is added,
at most MAX_ADDED. Complexes and sets are skipped (written down in a note), never guessed.
# Compact port of src/t2pw/vision/extend/reactome.py at 7d6d9dce: split_name 30-33, part_of 45-67 (simple entities
#   and single proteins only), species_of 130-136, fetch 139-191 (mapping by UniProt and ChEBI, overlap >= 2).
#   WikiPathways (wikipathways.py) and PathBank (pathbank.py) candidates are not ported yet; see README.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..lookup.compounds import chebi_num
from ..lookup.http import FetchError
from ..lookup.quote_org import not_checked
from ..model import Compound, Evidence, Participant, Pathway, Protein, Reaction

BASE = "https://reactome.org/ContentService"
MAX_ADDED = 10
MAX_PROBES = 30
_SUFFIX = re.compile(r"\s*\[([^\]]+)\]\s*$")


def split_name(display: str) -> tuple[str, Optional[str]]:
    m = _SUFFIX.search(display or "")
    return (display[:m.start()].strip(), m.group(1)) if m else ((display or "").strip(), None)


def species(f: Any, taxon: Optional[int]) -> Optional[dict]:
    for sp in f.get_json(f"{BASE}/data/species/all") or []:
        if taxon and str(sp.get("taxId")) == str(taxon):
            return sp
    return None


def best_pathway(f: Any, pw: Pathway, tax: str) -> Optional[tuple[dict, int]]:
    probes = [("UniProt", p.uniprot) for p in pw.proteins if p.uniprot][:MAX_PROBES // 2]
    probes += [("ChEBI", chebi_num(c.chebi)) for c in pw.compounds if c.chebi and not c.side][:MAX_PROBES // 2]
    hits: dict[str, dict] = {}
    for res, ident in probes:
        for p in f.get_json(f"{BASE}/data/mapping/{res}/{ident}/pathways", {"species": tax}) or []:
            h = hits.setdefault(p["stId"], {"pw": p, "n": 0})
            h["n"] += 1
    ranked = sorted((h for h in hits.values() if h["n"] >= 2), key=lambda h: (-h["n"], h["pw"]["stId"]))
    return (ranked[0]["pw"], ranked[0]["n"]) if ranked else None


def _part(pe: dict) -> Optional[dict]:
    name, place = split_name(pe.get("displayName") or "")
    refs = pe.get("refEntities") or []
    if pe.get("schemaClass") == "SimpleEntity" and len(refs) == 1:
        return {"type": "compound", "name": name, "chebi": f"CHEBI:{refs[0].get('identifier')}", "place": place}
    prot = [r for r in refs if r.get("schemaClass") in ("ReferenceGeneProduct", "ReferenceIsoform")]
    if pe.get("schemaClass") == "EntityWithAccessionedSequence" and len(prot) == 1:
        return {"type": "protein", "name": name, "uniprot": prot[0].get("identifier"), "place": place}
    return None


def read_step(f: Any, st: str) -> Optional[dict]:
    q = f.get_json(f"{BASE}/data/query/{st}") or {}
    pes = {p.get("peDbId"): p for p in f.get_json(f"{BASE}/data/participants/{st}") or []}

    def ids(v: Any) -> list:
        return list(dict.fromkeys(x if isinstance(x, int) else x.get("dbId") for x in v or [] if isinstance(x, (int, dict))))
    side = {}
    for k in ("input", "output"):
        parts = [_part(pes.get(i, {})) for i in ids(q.get(k))]
        if not parts or any(p is None or p["type"] != "compound" for p in parts):
            return None
        side[k] = parts
    enz = []
    for ca in ids(q.get("catalystActivity")):
        act = f.get_json(f"{BASE}/data/query/{ca}") or {}
        p = _part(pes.get((act.get("physicalEntity") or {}).get("dbId"), {}))
        if p and p["type"] == "protein":
            enz.append(p)
    return {"st": st, "name": q.get("displayName"), "in": side["input"], "out": side["output"], "enz": enz}


def _compound(pw: Pathway, part: dict, ev: Evidence) -> Compound:
    n = chebi_num(part["chebi"])
    for c in pw.compounds:
        if chebi_num(c.chebi) == n:
            return c
    c = Compound(id=pw.next_id("c"), name=part["name"], chebi=part["chebi"], evidence=[ev])
    pw.compounds.append(c)
    return c


def _protein(pw: Pathway, part: dict, ev: Evidence) -> Protein:
    for p in pw.proteins:
        if p.uniprot and p.uniprot == part["uniprot"]:
            return p
    p = Protein(id=pw.next_id("p"), name=part["name"], uniprot=part["uniprot"], evidence=[ev])
    pw.proteins.append(p)
    return p


def extend(pw: Pathway, f: Any, llm: Any = None) -> int:
    try:
        sp = species(f, pw.taxon)
        if not sp:
            pw.note("pathway", "info", "Extend: the organism is not in Reactome, so no possible steps were added.")
            return 0
        best = best_pathway(f, pw, str(sp["taxId"]))
        if not best:
            pw.note("pathway", "info", "Extend: no Reactome pathway shares two or more ids with these steps.")
            return 0
        rp, overlap = best
        events = f.get_json(f"{BASE}/data/pathway/{rp['stId']}/containedEvents") or []
    except FetchError as e:
        not_checked(pw, "Reactome", "Extend: possible steps from Reactome", e)
        return 0
    ours = {chebi_num(pw.compound(x.ref).chebi) for r in pw.reactions for x in r.inputs + r.outputs
            if pw.compound(x.ref) and pw.compound(x.ref).chebi and not pw.compound(x.ref).side}
    have = {(frozenset(chebi_num(pw.compound(x.ref).chebi) for x in r.inputs if pw.compound(x.ref)),
             frozenset(chebi_num(pw.compound(x.ref).chebi) for x in r.outputs if pw.compound(x.ref))) for r in pw.reactions}
    added, skipped = 0, 0
    for ev in events:
        if added >= MAX_ADDED:
            break
        if not isinstance(ev, dict) or ev.get("schemaClass") != "Reaction":
            continue
        try:
            step = read_step(f, ev["stId"])
        except FetchError as e:
            not_checked(pw, "Reactome", "Extend: the Reactome events left", e)
            break
        if step is None:
            skipped += 1
            continue
        ins = {chebi_num(p["chebi"]) for p in step["in"]}
        outs = {chebi_num(p["chebi"]) for p in step["out"]}
        if not (ins | outs) & ours or (frozenset(ins), frozenset(outs)) in have:
            continue
        e = Evidence(kind="db", db="Reactome", accession=step["st"], note=f"from Reactome pathway {rp['stId']}")
        r = Reaction(id=pw.next_id("r"), inputs=[Participant(_compound(pw, p, e).id) for p in step["in"]],
                     outputs=[Participant(_compound(pw, p, e).id) for p in step["out"]],
                     enzymes=[_protein(pw, p, e).id for p in step["enz"]], status="possible", evidence=[e])
        pw.reactions.append(r)
        have.add((frozenset(ins), frozenset(outs)))
        added += 1
    pw.note("pathway", "info", f"Extend: {added} possible steps added from Reactome {rp['stId']} "
                               f"({rp.get('displayName')}, {overlap} shared ids); {skipped} complex steps skipped.")
    pw.run["extend"] = {"source": "reactome", "pathway": rp["stId"], "added": added, "skipped": skipped}
    return added
