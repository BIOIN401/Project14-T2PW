"""Identity checks: is each id the right one for its element? Flag only; ids stay where they are.
# Ported as checks (they used to delete ids or refuse them) from src/t2pw at 7d6d9dce:
# chebi_agrees    service/final_payload_chebi_check.py crosscheck_chebi 300-373, _judge 226-242
# shared_id       clean_model/fill/fill.py:190-193 (D-109) and final_payload_reactions.py same_molecule 147-184
# id_kind         mapping/identity_admission.py find_kind_conflicting_accessions 821-867
# cofactor_used   mapping/identity_admission.py cofactor_participation 762-794
# class_term      pwml/compound_resolution.py _withhold_class_identity 420-466
# db_match_rule   pwml/compound_resolution.py _db_match_rule_decision 557-645 (short abbreviation, no exact ChEBI)
# uniprot_organism mapping/map_ids.py _uniprot_organism_matches 4547-4556, _uniprot_taxon_scope 4795-4847
"""
from __future__ import annotations

import re
from typing import Any

from ..build.merge import name_key
from ..lookup import sources as S
from ..lookup.compounds import chebi_num, same_molecule
from ..lookup.proteins import ACC
from ..model import Pathway

CLASS_WORDS = re.compile(r"^(an?|some)\s|\b(fatty acids?|acyl-coa|lipids?|sugars?|amino acids?|phospholipids?|"
                         r"proteins?|carbohydrates?|metabolites?|compounds?|derivatives?|esters?|alcohols?|aldehydes?)\b",
                         re.I)


def chebi_agrees(pw: Pathway, f: Any) -> None:
    for c in pw.compounds:
        n = chebi_num(c.chebi)
        if not n:
            continue
        try:
            info = S.chebi_compound(f, n)  # a cache hit after the lookup stage
        except Exception as e:  # noqa: BLE001
            pw.add_check("chebi_agrees", c.id, "unknown", "chebi", f"ChEBI not reached: {e}", field="chebi")
            continue
        if not info:
            pw.add_check("chebi_agrees", c.id, "flag", "chebi", f"ChEBI has no record for {c.chebi}", field="chebi")
            continue
        theirs = {name_key(x) for x in [info.get("name") or "", info.get("ascii_name") or ""] + info.get("synonyms", []) if x}
        ours = {name_key(x) for x in [c.name] + [s for s in c.synonyms if s not in (info.get("synonyms") or [])]}
        if ours & theirs:
            pw.add_check("chebi_agrees", c.id, "pass", "chebi", "name or synonym agrees", field="chebi")
        else:
            pw.add_check("chebi_agrees", c.id, "flag", "chebi",
                         f'ChEBI calls {c.chebi} "{info.get("name")}", which does not match "{c.name}"', field="chebi")
        if info.get("is_r_group") and not c.is_class:
            pw.add_check("class_term", c.id, "flag", "chebi", f"{c.chebi} is a ChEBI class placeholder", field="chebi")


def shared_id(pw: Pathway) -> None:
    families = pw.run.get("chebi_families") or {}
    # Compounds that are one molecule were already joined by lookup.compounds.remerge_same_ids, so an id still on
    # two elements means two different things (a class and a member, or a wrong match).
    for field, items in (("chebi", pw.compounds), ("pathbank", pw.compounds), ("uniprot", pw.proteins)):
        by: dict[str, list] = {}
        for el in items:
            v = getattr(el, field, None)
            if v:
                by.setdefault(str(v).upper(), []).append(el)
        for v, els in by.items():
            if len(els) < 2:
                continue
            if field != "uniprot" and all(same_molecule(els[0], e, families) == "currency_family" for e in els[1:]):
                continue  # one side molecule kept apart on purpose (e.g. one per place)
            names = ", ".join(e.name for e in els)
            for e in els:
                pw.add_check("shared_id", e.id, "flag", "rule", f"{v} is on {len(els)} elements: {names}", field=field)


def id_kind(pw: Pathway) -> None:
    for c in pw.compounds:
        for fld in ("chebi", "kegg", "hmdb", "pubchem"):
            v = getattr(c, fld) or ""
            if ACC.match(v):
                pw.add_check("id_kind", c.id, "flag", "rule", f"{fld} {v} looks like a UniProt accession", field=fld)
        if c.kegg and not re.fullmatch(r"[CDG]\d{5}", c.kegg):
            pw.add_check("id_kind", c.id, "flag", "rule", f"KEGG id {c.kegg} is not a compound id", field="kegg")
    for p in pw.proteins:
        if p.uniprot and not ACC.match(p.uniprot):
            pw.add_check("id_kind", p.id, "flag", "rule", f"{p.uniprot} is not a UniProt accession", field="uniprot")


def cofactor_used(pw: Pathway) -> None:
    used = {x.ref for r in pw.reactions for x in r.inputs + r.outputs} | {c for t in pw.transports for c in t.cargo}
    used |= {g.regulator for g in pw.regulations}
    used |= {m for p in pw.proteins for m in p.members}
    for c in pw.compounds:
        if c.id not in used:
            pw.add_check("cofactor_used", c.id, "flag", "rule", "listed but no step uses it")


def class_term(pw: Pathway) -> None:
    for c in pw.compounds:
        if (c.is_class or CLASS_WORDS.search(c.name)) and (c.chebi or c.pubchem or c.hmdb):
            pw.add_check("class_term", c.id, "flag", "rule",
                         f'"{c.name}" reads as a class of compounds but carries one compound\'s id')


def db_match_rule(pw: Pathway) -> None:
    for c in pw.compounds:
        evs = [e for e in c.evidence if e.kind == "db"]
        if c.chebi and any(e.db == "PubChem" and "lists" in (e.note or "") for e in evs):
            pw.add_check("db_match_rule", c.id, "flag", "pubchem", "ChEBI id came only through PubChem's synonym list",
                         field="chebi")
        if (c.chebi or c.pubchem) and len(re.sub(r"\W", "", c.name)) <= 4 and not c.side:
            pw.add_check("db_match_rule", c.id, "flag", "rule", f'"{c.name}" is a short abbreviation matched by name')


def uniprot_organism(pw: Pathway) -> None:
    for p in pw.proteins:
        if not p.uniprot:
            continue
        if not pw.taxon or not p.taxon:
            pw.add_check("uniprot_organism", p.id, "unknown", "uniprot", "no taxon to compare", field="uniprot")
        elif p.taxon == pw.taxon:
            pw.add_check("uniprot_organism", p.id, "pass", "uniprot", "same organism", field="uniprot")
        else:
            pw.add_check("uniprot_organism", p.id, "flag", "uniprot",
                         f"the UniProt entry is from taxon {p.taxon}, the pathway is taxon {pw.taxon}", field="uniprot")
