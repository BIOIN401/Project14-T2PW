"""SBML Level 3 Version 2 from the Pathway, with python-libsbml.

Reads places as compartments, compounds and proteins as species (one species per element per place it is used
in), reactions and transports as reactions, enzymes, transporters and regulators as modifiers, every database
id as a bqbiol:is annotation, and every flagged check as a t2pw:check annotation.
Skips steps with status "possible", summary steps (build/summary.py), steps that change nothing (a side empty or both sides equal), and species used only by them. A compound with no id is still a species,
with a note that says so.
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Optional

from ..model import Compound, Pathway, Protein, clean
from . import sbo

NS = "https://t2pw.wishartlab.com/slim"  # our own annotation namespace
NOWHERE = "not_stated"


def _sid(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    return s if re.match(r"[A-Za-z_]", s) else "_" + s


def _uris(el) -> list[str]:
    out = []
    if isinstance(el, Compound):
        if el.chebi:
            out.append(f"https://identifiers.org/{el.chebi}" if el.chebi.upper().startswith("CHEBI:")
                       else f"https://identifiers.org/CHEBI:{el.chebi}")
        if el.kegg:
            out.append(f"https://identifiers.org/kegg.compound:{el.kegg}")
        if el.hmdb:
            out.append(f"https://identifiers.org/hmdb:{el.hmdb}")
        if el.pubchem:
            out.append(f"https://identifiers.org/pubchem.compound:{el.pubchem}")
        if el.drugbank:
            out.append(f"https://identifiers.org/drugbank:{el.drugbank}")
        if el.inchikey:
            out.append(f"https://identifiers.org/inchikey:{el.inchikey}")
    elif isinstance(el, Protein):
        if el.uniprot:
            out.append(f"https://identifiers.org/uniprot:{el.uniprot}")
        if el.ncbi_gene:
            out.append(f"https://identifiers.org/ncbigene:{el.ncbi_gene}")
        if el.drugbank:
            out.append(f"https://identifiers.org/drugbank:{el.drugbank}")
        for e in el.ec:
            out.append(f"https://identifiers.org/ec-code:{e}")
    return out


def _cv(libsbml, sbase, uris: list[str], qual) -> None:
    if not uris:
        return
    if not sbase.isSetMetaId():
        sbase.setMetaId("meta_" + sbase.getId())
    cv = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
    cv.setBiologicalQualifierType(qual)
    for u in uris:
        cv.addResource(u)
    sbase.addCVTerm(cv)


def _notes(sbase, lines: list[str]) -> None:
    if lines:
        body = "".join(f"<p>{html.escape(clean(x, chr(0xfffd)))}</p>" for x in lines)
        sbase.setNotes(f'<body xmlns="http://www.w3.org/1999/xhtml">{body}</body>')


def _check_ann(libsbml, sbase, checks, scope: str = "core") -> None:
    """Flagged checks as <t2pw:checks>; a neighbour step also carries scope="neighbour" on that one element (SBML
    allows one top-level annotation element per namespace)."""
    flagged = [c for c in checks if c.verdict == "flag"]
    if not flagged and scope != "neighbour":
        return
    esc = lambda x: html.escape(clean(x, chr(0xfffd)))  # noqa: E731
    inner = "".join(f'<t2pw:check name="{esc(c.name)}" verdict="flag" source="{esc(c.source)}">'
                    f"{esc(c.detail)}</t2pw:check>" for c in flagged)
    attr = ' scope="neighbour"' if scope == "neighbour" else ""
    if not sbase.isSetMetaId():
        sbase.setMetaId("meta_" + sbase.getId())
    sbase.appendAnnotation(f'<annotation><t2pw:checks xmlns:t2pw="{NS}"{attr}>{inner}</t2pw:checks></annotation>')


def write_sbml(pw: Pathway, path: Path) -> list[str]:
    """Write SBML. Returns problems: libsbml consistency errors (warnings are left out)."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId(_sid("pathway_" + (pw.name or "unnamed")))
    model.setName(pw.name or "unnamed")
    model.setSubstanceUnits("mole")
    model.setTimeUnits("second")
    model.setExtentUnits("mole")
    if pw.taxon:
        _cv(libsbml, model, [f"https://identifiers.org/taxonomy:{pw.taxon}"], libsbml.BQB_OCCURS_IN)
    _notes(model, [f"Organism: {pw.organism}", f"Papers: {', '.join(p.id for p in pw.papers)}",
                   "Made by t2pw_slim from pathway.json."])
    checks_by: dict[str, list] = {}
    for ck in pw.checks:
        checks_by.setdefault(ck.about, []).append(ck)

    # a step with an empty side, or the same compounds on both sides, changes nothing (pwml reaction_sides leaves it out too)
    rx = [r for r in pw.reactions if r.status != "possible" and not r.summary_of
          and r.inputs and r.outputs and {p.ref for p in r.inputs} != {p.ref for p in r.outputs}]
    tx = [t for t in pw.transports if t.status != "possible"]
    used_places = {r.place or NOWHERE for r in rx}
    for t in tx:
        used_places |= {t.from_place or NOWHERE, t.to_place or NOWHERE}
    comp_ids: dict[str, str] = {}
    for key in sorted(used_places, key=lambda k: (k == NOWHERE, k)):
        c = model.createCompartment()
        cid = _sid("comp_" + key)
        c.setId(cid)
        c.setConstant(True)
        c.setSpatialDimensions(3)
        c.setSize(1.0)
        c.setSBOTerm("SBO:0000290")
        pl = pw.place(key)
        if pl is not None:
            c.setName(pl.name)
            _cv(libsbml, c, [f"https://identifiers.org/{x}" for x in (pl.go, pl.cl, pl.bto) if x], libsbml.BQB_IS)
            _check_ann(libsbml, c, checks_by.get(pl.key, []))
        else:
            c.setName("place not stated")
        comp_ids[key] = cid

    elements = pw.by_id()
    species: dict[tuple[str, str], str] = {}

    def sp(eid: str, place: Optional[str]) -> str:
        key = (eid, place or NOWHERE)
        if key in species:
            return species[key]
        el = elements[eid]
        s = model.createSpecies()
        sid = _sid(f"{eid}_{place or NOWHERE}")
        s.setId(sid)
        s.setName(el.name)
        s.setCompartment(comp_ids[place or NOWHERE])
        s.setHasOnlySubstanceUnits(False)
        s.setBoundaryCondition(False)
        s.setConstant(False)
        s.setInitialConcentration(0.0)
        if isinstance(el, Compound):
            s.setSBOTerm(sbo.ENTITY_SBO["nucleic_acid" if el.nucleic else "compound"])
        else:
            s.setSBOTerm(sbo.ENTITY_SBO["complex" if el.members else "protein"])
        uris = _uris(el)
        _cv(libsbml, s, uris, libsbml.BQB_IS)
        lines = []
        if not uris:
            lines.append("No database id found; kept because the paper states it.")
        if getattr(el, "synonyms", None):
            lines.append("Also called: " + ", ".join(el.synonyms[:8]))
        if isinstance(el, Compound) and el.formula:
            lines.append(f"Formula: {el.formula}")
        _notes(s, lines)
        _check_ann(libsbml, s, checks_by.get(eid, []))
        species[key] = sid
        return sid

    def coef(v: Optional[float]) -> float:
        return float(v) if v is not None else 1.0

    regs_by: dict[str, list] = {}
    for g in pw.regulations:
        regs_by.setdefault(g.target, []).append(g)

    for r in rx:
        re_ = model.createReaction()
        re_.setId(_sid(r.id))
        names = " + ".join(elements[p.ref].name for p in r.inputs) + " -> " + \
            " + ".join(elements[p.ref].name for p in r.outputs)
        re_.setName(names[:250])
        re_.setReversible(bool(r.reversible))
        re_.setSBOTerm("SBO:0000176")
        for p in r.inputs:
            x = re_.createReactant()
            x.setSpecies(sp(p.ref, r.place))
            x.setStoichiometry(coef(p.coef))
            x.setConstant(True)
        for p in r.outputs:
            x = re_.createProduct()
            x.setSpecies(sp(p.ref, r.place))
            x.setStoichiometry(coef(p.coef))
            x.setConstant(True)
        for e in r.enzymes:
            m = re_.createModifier()
            m.setSpecies(sp(e, r.place))
            m.setSBOTerm(sbo.ROLE_SBO["catalyst"])
        for g in regs_by.get(r.id, []):
            m = re_.createModifier()
            m.setSpecies(sp(g.regulator, r.place))
            m.setSBOTerm(sbo.role_sbo({"activates": "activator", "inhibits": "inhibitor"}.get(g.effect, "")))
        uris = ([f"https://identifiers.org/rhea:{r.rhea.split(':')[-1]}"] if r.rhea else []) + \
            [f"https://identifiers.org/ec-code:{e}" for e in r.ec]
        _cv(libsbml, re_, uris, libsbml.BQB_IS)
        lines = [f"{e.paper}: {e.quote}" for e in r.evidence if e.kind == "paper" and e.quote][:3]
        lines += [f"{e.db} {e.accession}" for e in r.evidence if e.kind == "db" and e.db in ("KEGG", "Reactome", "Plant Reactome")][:3]
        if r.scope == "neighbour":
            lines.append("Neighbour step: stated in the paper, but part of another pathway the paper also describes.")
        if r.place_from and r.place_from.startswith("the one step"):
            lines.append("Place guessed: the paper gives no place for this first or last step of the route; its "
                         "compartment is the one of the only step next to it.")
        elif r.place_from:
            lines.append(f"Place from {r.place_from}: the paper gives no place for this step; its compartment is the "
                         "one the enzyme is annotated in.")
        elif r.place_inferred:
            lines.append("Place inferred: the paper gives no place for this step; its compartment is the one of the "
                         "stated steps next to it.")
        if any(p.coef is None for p in r.inputs + r.outputs):
            lines.append("Stoichiometry 1 is written where the paper and Rhea gave none.")
        _notes(re_, lines)
        _check_ann(libsbml, re_, checks_by.get(r.id, []), r.scope)

    for t in tx:
        re_ = model.createReaction()
        re_.setId(_sid(t.id))
        re_.setName(("transport of " + ", ".join(elements[c].name for c in t.cargo))[:250])
        re_.setReversible(False)
        re_.setSBOTerm("SBO:0000655")
        for c in t.cargo:
            a = re_.createReactant()
            a.setSpecies(sp(c, t.from_place))
            a.setStoichiometry(1.0)
            a.setConstant(True)
            b = re_.createProduct()
            b.setSpecies(sp(c, t.to_place))
            b.setStoichiometry(1.0)
            b.setConstant(True)
        for x in t.transporters:
            m = re_.createModifier()
            m.setSpecies(sp(x, t.from_place))
            m.setSBOTerm(sbo.MODIFIER)
        lines = [f"{e.paper}: {e.quote}" for e in t.evidence if e.kind == "paper" and e.quote][:3]
        lines += [f"{e.db} {e.accession}" for e in t.evidence if e.kind == "db" and e.db in ("KEGG", "Reactome", "Plant Reactome")][:3]
        if t.scope == "neighbour":
            lines.append("Neighbour step: stated in the paper, but part of another pathway the paper also describes.")
        if t.inferred_side:
            lines.append(f"Place inferred: the paper names one side of this transport; the {t.inferred_side} side is the "
                         "other side of the membrane it crosses.")
        _notes(re_, lines)
        _check_ann(libsbml, re_, checks_by.get(t.id, []), t.scope)

    problems = []
    doc.setConsistencyChecks(libsbml.LIBSBML_CAT_UNITS_CONSISTENCY, False)
    doc.setConsistencyChecks(libsbml.LIBSBML_CAT_MODELING_PRACTICE, False)
    doc.checkConsistency()
    for i in range(doc.getNumErrors()):
        err = doc.getError(i)
        if err.getSeverity() >= libsbml.LIBSBML_SEV_ERROR:
            problems.append(f"SBML {err.getErrorId()}: {err.getMessage().strip()[:200]}")
    path.write_text(libsbml.writeSBMLToString(doc), encoding="utf-8")
    return problems
