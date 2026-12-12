"""OQ-70: the SBML says what the drawing shows. One test per numbered item of the brief, on small hand-made payloads, reading the XML.

Fields read: `completion` (OQ-40: Rhea record, participants with `slot`), `stated_stoichiometry` / `reversible` with their quotes (OQ-30),
`db_added` (OQ-40), actor `provenance` (OQ-20), `mentioned_not_placed` (OQ-20 / OQ-30). The inferred-transport field (OQ-42) is not on this
branch's base: the test for it uses `provenance: "inferred"` (the payload's own provenance word) and `inferred_basis`, both provisional until
OQ-42's RESULT names them. Nothing here reaches the network.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import pytest

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.clean_model.export import sbo as S

SB = "{%s}" % X.SBML_NS
TW = "{%s}" % X.T2PW_NS
NS = {"s": X.SBML_NS, "t": X.T2PW_NS}


def _part(side, name, slot, coef, stated, added=False, was=None):
    return {"side": side, "name": name, "chebi_id": None, "rhea_component": None, "coefficient": coef, "stated_by_paper": stated,
            "matched_by": None, "name_at_anchoring": was or name, "slot": slot, "added": added, "placeholder": False}


def _rhea(parts, rid="RHEA:11111"):
    return {"source": "rhea", "rhea_id": rid, "rhea_uri": "https://www.rhea-db.org/rhea/" + rid[5:], "ec": "1.1.1.1", "equation": "x = y",
            "orientation": "as_written", "via": "uniprot", "chosen_by": "only_fitting_record", "enzyme_basis": "identifier",
            "retrieved": "2026-12-10", "participants": parts, "paper_only": [], "balance": "balanced"}


def enz(name, prov="extracted", role="catalyst"):
    return {"entity": name, "entity_type": "protein", "role": role, "provenance": prov, "evidence": "e"}


def payload():
    return {
        "biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"},
                              {"name": "peri", "species": "Escherichia coli", "subcellular_location": "periplasm"}],
        "entities": {
            "species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
            "subcellular_locations": [{"name": "cytoplasm"}, {"name": "periplasm"}],
            "compounds": [{"name": "A"}, {"name": "B"}, {"name": "C"},
                          {"name": "ATP", "chebi_id": "30616", "provenance": "enriched", "mapped_ids": {"chebi": "30616"},
                           "db_added": {"source": "rhea", "accession": "RHEA:11111", "chebi_id": "CHEBI:30616", "chebi_name": "ATP(4-)"}}],
            "proteins": [{"name": n, "provenance": "extracted"} for n in ("EnzX", "EnzY", "Act1", "Inh1", "BirA", "BioX")],
            "protein_complexes": [],
            "nucleic_acids": [{"name": "operon"}],
        },
        "processes": {"reactions": [], "transports": [], "interactions": []},
    }


def rx(name, ins, outs, enzymes=None, **kw):
    return {"name": name, "inputs": list(ins), "outputs": list(outs), "biological_state": "cyto", "evidence": "q " + name,
            "enzymes": enzymes or [], **kw}


def doc(p):
    return ET.fromstring(X.sbml_text(build_from_payload(p, {})).encode("utf-8"))


def rxs(root):
    return {r.get("name"): r for r in root.iter(SB + "reaction")}


def sp_name(root):
    return {s.get("id"): s.get("name") for s in root.iter(SB + "species")}


def coefs(r):
    """{(side, species name): (stoichiometry attribute, t2pw:stoichiometry annotation element)}"""
    root_names = {}
    out = {}
    for side, tag in (("in", "listOfReactants"), ("out", "listOfProducts")):
        for sr in r.findall("s:%s/s:speciesReference" % tag, NS):
            out.setdefault(side, []).append((sr.get("species"), sr.get("stoichiometry"), sr.find("s:annotation/t:stoichiometry", NS)))
    return out, root_names


def by_name(root, r, side):
    names = sp_name(root)
    out, _ = coefs(r)
    return {names[sid]: (st, an) for sid, st, an in out.get(side, [])}


# ---- 1. stoichiometry -------------------------------------------------------------------------------------------------------

def test_a_coefficient_the_paper_stated_is_written_and_says_so():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], stated_stoichiometry={"A": 2}, stoichiometry_evidence="two molecules of A condense")]
    root = doc(p)
    ins, outs = by_name(root, rxs(root)["r"], "in"), by_name(root, rxs(root)["r"], "out")
    st, an = ins["A"]
    assert st == "2.0" and an.get("state") == "stated" and an.get("source") == "paper" and an.get("label") == "paper"
    assert an.get("quote") == "two molecules of A condense"
    assert outs["B"][0] is None and outs["B"][1].get("state") == "unstated"  # B was not stated: no attribute, never a default 1


def test_a_stated_number_with_no_quote_is_not_the_papers():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], stated_stoichiometry={"A": 2})]
    root = doc(p)
    st, an = by_name(root, rxs(root)["r"], "in")["A"]
    assert st is None and an.get("state") == "unstated"


def test_a_coefficient_from_the_rhea_record_is_written_with_its_accession_and_counted_apart():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["B"], ["C", "ATP"], completion=_rhea([
        _part("input", "B", 0, 1, True), _part("output", "C", 0, 2, True), _part("output", "ATP", 1, 1, False, added=True)]))]
    root = doc(p)
    r = rxs(root)["r"]
    ins, outs = by_name(root, r, "in"), by_name(root, r, "out")
    assert ins["B"][0] == "1.0" and outs["C"][0] == "2.0" and outs["ATP"][0] == "1.0"
    for n in ("C", "ATP"):
        an = outs[n][1]
        assert an.get("source") == "rhea" and an.get("label") == "db" and an.get("accession") == "RHEA:11111" and an.get("retrieved") == "2026-12-10"
    assert outs["C"][1].get("participantLabel") == "paper"  # stated by the paper, its number from the record
    assert outs["ATP"][1].get("participantLabel") == "db" and outs["ATP"][1].get("participantAccession") == "RHEA:11111"
    c = root.find("s:model/s:annotation/t:info/t:statedCounts", NS)
    assert c.get("stoichiometryStated") == "0" and c.get("stoichiometryFromDatabase") == "3" and c.get("speciesReferences") == "3"
    assert "taken from a database record for 3" in "".join(root.find("s:model/s:notes", NS).itertext())
    comp = r.find("s:annotation/t:info/t:completion", NS)
    assert comp.get("accession") == "RHEA:11111" and comp.get("label") == "db"


def test_a_coefficient_with_no_source_stays_unwritten_and_a_none_completion_says_why():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["C"], ["A"], completion={"source": "none", "reason": "no_fitting_record", "detail": "x", "candidates": []})]
    root = doc(p)
    r = rxs(root)["r"]
    for side in ("in", "out"):
        for st, an in by_name(root, r, side).values():
            assert st is None and an.get("state") == "unstated"
    comp = r.find("s:annotation/t:info/t:completion", NS)  # item 7: not anchored, said in the file
    assert comp.get("source") == "none" and comp.get("reason") == "no_fitting_record"
    assert "stoichiometry=" not in ET.tostring(r, encoding="unicode").replace("stoichiometryStated", "")


def test_the_paper_wins_over_the_record_and_the_difference_is_named():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["A"], ["C"], stated_stoichiometry={"A": 2}, stoichiometry_evidence="two A",
                                      completion=_rhea([_part("input", "A", 0, 1, True), _part("output", "C", 0, 1, True)]))]
    root = doc(p)
    st, an = by_name(root, rxs(root)["r"], "in")["A"]
    assert st == "2.0" and an.get("source") == "paper" and an.get("databaseCoefficient") == "1.0"
    c = root.find("s:model/s:annotation/t:info/t:statedCounts", NS)
    assert c.get("stoichiometryStated") == "1" and c.get("stoichiometryFromDatabase") == "1"


def test_a_slot_that_no_longer_holds_the_molecule_is_not_trusted():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["B"], ["C"], completion=_rhea([_part("input", "B", 0, 3, True, was="zzz"), _part("output", "C", 0, 1, True)]))]
    root = doc(p)
    r = rxs(root)["r"]
    st, an = by_name(root, r, "in")["B"]
    assert st is None and an.get("state") == "unstated" and an.get("participantLabel") == "unknown"
    assert any("slot 0" in (n.text or "") for n in r.iter(TW + "stoichiometryNote"))


def test_a_stated_coefficient_finds_its_molecule_by_the_papers_spelling_and_names_one_that_it_cannot():
    p = payload()
    p["entities"]["compounds"][0]["raw_name"] = "compound alpha"
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], stated_stoichiometry={"compound alpha": 2, "ghost": 3}, stoichiometry_evidence="q")]
    root = doc(p)
    r = rxs(root)["r"]
    assert by_name(root, r, "in")["compound alpha"][0] == "2.0"  # OQ-50: the species is shown under the paper's own spelling
    assert any("ghost" in (n.text or "") for n in r.iter(TW + "stoichiometryNote"))


# ---- 2. database-added species ----------------------------------------------------------------------------------------------

def test_a_species_a_record_added_carries_source_and_accession():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["B"], ["C", "ATP"], completion=_rhea([
        _part("input", "B", 0, 1, True), _part("output", "C", 0, 1, True), _part("output", "ATP", 1, 1, False, added=True)]))]
    root = doc(p)
    atp = next(s for s in root.iter(SB + "species") if s.get("name") == "ATP")
    da = atp.find("s:annotation/t:info/t:dbAdded", NS)
    assert da.get("label") == "db" and da.get("accession") == "RHEA:11111" and da.get("source") == "rhea"
    assert atp.find("s:annotation/t:info/t:entity", NS).get("label") == "db"
    assert "https://identifiers.org/chebi/CHEBI:30616" in ET.tostring(atp, encoding="unicode")  # the record's own id is an identity, not a guess
    b = next(s for s in root.iter(SB + "species") if s.get("name") == "B")
    assert b.find("s:annotation/t:info/t:dbAdded", NS) is None  # a stated molecule is not marked


# ---- 3. reversibility -------------------------------------------------------------------------------------------------------

def test_reversible_true_only_when_the_paper_stated_it_with_its_quote():
    p = payload()
    p["processes"]["reactions"] = [rx("stated", ["A"], ["B"], reversible=True, reversible_evidence="A and B interconvert"),
                                   rx("no quote", ["B"], ["C"], reversible=True),
                                   rx("silent", ["C"], ["A"]),
                                   rx("irreversible", ["A"], ["C"], reversible=False, reversible_evidence="one-way")]
    root = doc(p)
    r = rxs(root)
    assert r["stated"].get("reversible") == "true" and r["stated"].find("s:annotation/t:info/t:directionStated", NS).text == "true"
    assert r["stated"].find("s:annotation/t:info/t:directionEvidence", NS).text == "A and B interconvert"
    for n in ("no quote", "silent"):
        assert r[n].get("reversible") == "false" and r[n].find("s:annotation/t:info/t:directionStated", NS).text == "false"
    assert r["irreversible"].get("reversible") == "false" and r["irreversible"].find("s:annotation/t:info/t:directionStated", NS).text == "true"
    c = root.find("s:model/s:annotation/t:info/t:statedCounts", NS)
    assert c.get("directionStated") == "2"


# ---- 4. regulation as modifiers ---------------------------------------------------------------------------------------------

def mods(root, r):
    names = sp_name(root)
    return sorted((names[m.get("species")], m.get("sboTerm")) for m in r.iter(SB + "modifierSpeciesReference"))


def reg_payload():
    p = payload()
    p["processes"]["reactions"] = [rx("r1", ["A"], ["B"], [enz("EnzX")]), rx("r2", ["B"], ["C"], [enz("EnzX"), enz("EnzY")]),
                                   rx("r3", ["C"], ["A"], [enz("EnzY")])]
    p["processes"]["interactions"] = [
        {"entity_1": "Act1", "entity_2": "EnzX", "relationship": "activation", "evidence": "Act1 activates EnzX", "provenance": "extracted"},
        {"entity_1": "Inh1", "entity_2": "EnzX", "relationship": "inhibits", "evidence": "Inh1 inhibits EnzX"},
        {"entity_1": "A", "entity_2": "EnzY", "relationship": "binds", "evidence": "A binds EnzY"},  # no sign
        {"entity_1": "BirA", "entity_2": "operon", "relationship": "represses", "evidence": "BirA represses the operon"}]  # target in no reaction
    return p


def test_a_regulator_of_an_enzyme_is_a_modifier_on_every_reaction_the_enzyme_catalyses():
    root = doc(reg_payload())
    r = rxs(root)
    for n in ("r1", "r2"):
        assert ("Act1", "SBO:0000459") in mods(root, r[n]) and ("Inh1", "SBO:0000020") in mods(root, r[n]) and ("EnzX", "SBO:0000013") in mods(root, r[n])
    assert [m for m in mods(root, r["r3"]) if m[0] in ("Act1", "Inh1")] == []  # EnzX does not catalyse r3
    link = next(m for m in rxs(root)["r1"].iter(SB + "modifierSpeciesReference") if m.get("sboTerm") == "SBO:0000459")
    reg = link.find("s:annotation/t:info/t:regulation", NS)
    assert reg.get("interaction") == "i_1" and reg.get("target") == "EnzX"
    assert link.find("s:annotation/t:info/t:provenance", NS).get("label") == "paper"  # the link row came from the paper
    ixs = {i.get("id"): i for i in root.iter(TW + "interaction")}
    assert ixs["i_1"].get("modifierOn") == "r_1 r_2" and ixs["i_2"].get("modifierOn") == "r_1 r_2"  # the annotation stays, and says where it was realised


def test_a_link_with_no_sign_or_with_a_target_in_no_reaction_stays_an_annotation_only():
    root = doc(reg_payload())
    ixs = {i.get("id"): i for i in root.iter(TW + "interaction")}
    assert ixs["i_3"].get("modifierOn") is None and "no sign" in ixs["i_3"].get("annotationOnlyBecause")
    assert ixs["i_4"].get("modifierOn") is None and "no written reaction" in ixs["i_4"].get("annotationOnlyBecause")
    ids = {v: k for k, v in sp_name(root).items()}
    written = {m.get("species") for m in root.iter(SB + "modifierSpeciesReference")}
    # OQ-50: the end of a link is drawn, so BirA and the operon are species (old: no species); neither is a modifier of any reaction (the point of the test)
    assert ids["BirA"] not in written and ids["operon"] not in written
    assert len(ixs) == 4  # all four are still in the model annotation


def test_a_link_regulator_sits_where_the_drawing_draws_the_link_end_and_is_never_a_second_species():
    """The drawing draws a link entity to entity, so the regulator is one molecule in one place (urea cycle: N-acetylglutamate was
    two species, one in the step's place, one in its own). OQ-70b: that place is the one the drawing draws the link's end in (the link's own
    state, else the default state), not the one the data happens to hold for the molecule (old assertion: periplasm, the data placement)."""
    p = reg_payload()
    p["element_locations"] = {"protein_locations": [{"protein": "Act1", "biological_state": "peri"}]}
    root = doc(p)
    comps = {c.get("id"): c.get("name") for c in root.iter(SB + "compartment")}
    acts = [s for s in root.iter(SB + "species") if s.get("name") == "Act1"]
    # OQ-50 owns the place (old assertion, OQ-70b: cytoplasm, the default state): a link that states no place draws its end where the data places the
    # molecule, here the periplasm; the SBML reads the same resolved place, so there is still ONE species, and it is the modifier the link names
    assert [(s.get("name"), comps[s.get("compartment")]) for s in acts] == [("Act1", "periplasm")]
    ix = next(i for i in root.iter(TW + "interaction") if i.get("sourceName") == "Act1")
    assert ix.get("sourceSpecies") == acts[0].get("id") and acts[0].get("id") in {m.get("species") for m in root.iter(SB + "modifierSpeciesReference")}


def test_a_regulator_that_already_has_a_species_reuses_it_in_every_step_it_regulates():
    p = payload()
    p["processes"]["reactions"] = [rx("r1", ["A"], ["B"], [enz("EnzX")]), rx("r2", ["B"], ["C"], [enz("EnzX")], biological_state="peri")]
    p["processes"]["interactions"] = [{"entity_1": "A", "entity_2": "EnzX", "relationship": "inhibits", "evidence": "A inhibits EnzX"}]
    root = doc(p)
    assert len([s for s in root.iter(SB + "species") if s.get("name") == "A"]) == 1
    for n in ("r1", "r2"):
        assert ("A", "SBO:0000020") in mods(root, rxs(root)[n])  # the one species of A is the inhibitor of both steps


def test_a_regulator_of_a_transporter_stays_an_annotation_and_says_why():
    """The drawing draws such a link entity to entity and the SBGN export has no regulatory arc on a transport, so a modifier on the
    transport would be SBML-only content (cross_format: sbgn_regulatory_arc_missing). The link stays in t2pw:interactions."""
    p = payload()
    p["processes"]["transports"] = [{"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri",
                                     "transporters": [enz("EnzY", role="transporter")], "evidence": "q"}]
    p["processes"]["interactions"] = [{"entity_1": "Inh1", "entity_2": "EnzY", "relationship": "inhibits"}]
    root = doc(p)
    assert mods(root, rxs(root)["A export"]) == [("EnzY", "SBO:0000019")]
    ix = next(root.iter(TW + "interaction"))
    assert ix.get("modifierOn") is None and "transporter of a transport" in ix.get("annotationOnlyBecause")


def test_the_notes_never_promise_a_regulator_on_a_transport():
    """Review 2 finding 1: the model notes and the t2pw:interactions note must say what the code does (no regulator on a transport)."""
    p = payload()
    p["processes"]["transports"] = [{"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri",
                                     "transporters": [enz("EnzY", role="transporter")], "evidence": "q"}]
    p["processes"]["interactions"] = [{"entity_1": "Inh1", "entity_2": "EnzY", "relationship": "inhibits"}]
    root = doc(p)
    texts = ["".join(n.itertext()) for n in root.iter(SB + "notes")] + [n.get("note") or "" for n in root.iter(TW + "interactions")]
    said = [t for t in texts if "a signed link whose target catalyses" in t]
    assert len(said) == 2  # the model notes and the t2pw:interactions note
    for t in said:
        assert "catalyses or transports" not in t and "never on a transport" in t
    ix = next(root.iter(TW + "interaction"))
    assert "of no written reaction or transport" not in (ix.get("annotationOnlyBecause") or "")


def test_a_link_from_an_entity_to_itself_says_so():
    p = reg_payload()
    p["processes"]["interactions"] = [{"entity_1": "EnzX", "entity_2": "EnzX", "relationship": "activation", "evidence": "EnzX activates itself"}]
    root = doc(p)
    ix = next(root.iter(TW + "interaction"))
    assert ix.get("modifierOn") is None and "to itself" in ix.get("annotationOnlyBecause")


def test_a_regulator_is_only_as_strong_as_the_link_and_the_role_it_hangs_on():
    """OQ-70 review 1, blocking: 'NAG activates CPS1' landed on a step where CPS1 was only an inferred catalyst, labelled paper."""
    p = payload()
    p["processes"]["reactions"] = [rx("rInf", ["A"], ["B"], [enz("EnzX", prov="inferred")]), rx("rPap", ["B"], ["C"], [enz("EnzX")]),
                                   rx("rBoth", ["C"], ["A"], [enz("EnzX", prov="inferred"), enz("EnzY")])]
    p["processes"]["interactions"] = [{"entity_1": "Act1", "entity_2": "EnzX", "relationship": "activation", "evidence": "q", "provenance": "extracted"},
                                      {"entity_1": "Act1", "entity_2": "EnzY", "relationship": "activation", "evidence": "q", "provenance": "extracted"}]
    root = doc(p)
    names = sp_name(root)

    def reg(step):
        out = [(m, m.find("s:annotation/t:info/t:provenance", NS).get("label"), m.find("s:annotation/t:info/t:regulation", NS))
               for m in rxs(root)[step].iter(SB + "modifierSpeciesReference") if names[m.get("species")] == "Act1"]
        assert len(out) == 1  # one regulator is one modifier, however many targets it reaches
        return out[0]

    # OQ-70b (old assertion: a modifier labelled inferred on rInf): a step where the target is only an inferred catalyst gets no regulator at all
    assert [m for m in rxs(root)["rInf"].iter(SB + "modifierSpeciesReference") if names[m.get("species")] == "Act1"] == []
    assert reg("rPap")[1] == "paper"
    assert reg("rBoth")[1] == "paper"  # reached through an inferred and a paper catalyst: the better route is kept


def test_a_link_with_no_provenance_is_not_called_paper_by_a_paper_catalyst():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], [enz("EnzX")])]
    p["processes"]["interactions"] = [{"entity_1": "Act1", "entity_2": "EnzX", "relationship": "activation", "evidence": "q"}]
    root = doc(p)
    m = next(m for m in rxs(root)["r"].iter(SB + "modifierSpeciesReference") if m.get("sboTerm") == "SBO:0000459")
    assert m.find("s:annotation/t:info/t:provenance", NS).get("label") == "unknown"


def test_an_activator_that_is_also_the_catalyst_is_two_references_not_one():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], [enz("EnzX")], modifiers=[{"entity": "EnzX", "entity_type": "protein", "role": "activator"},
                                                                                     {"entity": "EnzX", "entity_type": "protein", "role": "activator"}])]
    root = doc(p)
    assert mods(root, rxs(root)["r"]) == [("EnzX", "SBO:0000013"), ("EnzX", "SBO:0000459")]  # duplicate of one role dropped, the second role kept


def test_a_role_word_outside_the_table_is_read_the_way_the_drawing_reads_it():
    assert S.role_sbo("repressor") == "SBO:0000020" and S.role_sbo("represses") == "SBO:0000020" and S.role_sbo("inducer") == "SBO:0000459"
    assert S.role_sbo("enzyme") == "SBO:0000013" and S.role_sbo("catalyst") == "SBO:0000013"
    assert S.role_sbo("cofactor") == S.MODIFIER == "SBO:0000019" and S.role_sbo("") == S.MODIFIER
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], [enz("EnzX", role="enzyme")], modifiers=[{"entity": "Inh1", "role": "repressor"}, {"entity": "Act1", "role": "inducer"}])]
    root = doc(p)
    assert mods(root, rxs(root)["r"]) == [("Act1", "SBO:0000459"), ("EnzX", "SBO:0000013"), ("Inh1", "SBO:0000020")]


# ---- 5. transporters --------------------------------------------------------------------------------------------------------

def test_a_transporter_is_a_modifier_marked_t2pw_transporter_never_the_catalyst_term():
    """The encoding (the kit's OQ-00c must match it): modifierSpeciesReference sboTerm SBO:0000019 plus a `t2pw:transporter` element in
    its annotation/t2pw:info. SBO:0000284 is an entity term: libsbml warns on it as a role (10708) and as a species term (10713)."""
    p = payload()
    p["processes"]["transports"] = [{"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri",
                                     "transporters": [enz("EnzY", role="transporter")], "evidence": "q"}]
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], [enz("EnzY")])]  # the same protein as a catalyst elsewhere stays a catalyst
    root = doc(p)
    t = rxs(root)["A export"]
    assert t.get("sboTerm") == "SBO:0000655" and mods(root, t) == [("EnzY", "SBO:0000019")]
    m = next(t.iter(SB + "modifierSpeciesReference"))
    assert m.find("s:annotation/t:info/t:role", NS).text == "transporter" and m.find("s:annotation/t:info/t:transporter", NS) is not None
    assert mods(root, rxs(root)["r"]) == [("EnzY", "SBO:0000013")]
    assert not any(m.find("s:annotation/t:info/t:transporter", NS) is not None for m in rxs(root)["r"].iter(SB + "modifierSpeciesReference"))
    assert "SBO:0000284" not in X.sbml_text(build_from_payload(p, {}))


# ---- every modifier says where the actor comes from -------------------------------------------------------------------------

def test_every_modifier_carries_the_actors_provenance_and_an_inferred_actor_is_marked():
    p = payload()
    p["processes"]["reactions"] = [rx("BioW", ["A"], ["B"], [enz("EnzX"), enz("BioX", prov="inferred")], modifiers=[{"entity": "Act1", "role": "activator"}])]
    root = doc(p)
    r = rxs(root)["BioW"]
    names = sp_name(root)
    lab = {names[m.get("species")]: m.find("s:annotation/t:info/t:provenance", NS).get("label") for m in r.iter(SB + "modifierSpeciesReference")}
    assert lab["EnzX"] == "paper" and lab["BioX"] == "inferred"
    assert all(m.find("s:annotation/t:info/t:provenance", NS) is not None for m in root.iter(SB + "modifierSpeciesReference"))


def test_a_database_actor_carries_its_accession():
    p = payload()
    ref = enz("EnzX")
    ref["provenance"] = "inferred"
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"], [ref])]
    m = build_from_payload(p, {})
    from t2pw.clean_model.model import Field, Prov
    m.reactions[0].catalysts[0].entity.prov = Prov("db", source="uniprot", accession="P12345")
    root = ET.fromstring(X.sbml_text(m).encode("utf-8"))
    pv = next(root.iter(SB + "modifierSpeciesReference")).find("s:annotation/t:info/t:provenance", NS)
    assert pv.get("label") == "db" and pv.get("accession") == "P12345" and pv.get("source") == "uniprot"
    assert Field  # (import kept for the next reader: the model's own types)


# ---- 6. inferred transports -------------------------------------------------------------------------------------------------

def test_an_inferred_transport_is_a_reaction_that_says_it_was_inferred_and_why():
    p = payload()
    p["processes"]["transports"] = [
        {"name": "A import", "cargo": "A", "from_biological_state": "peri", "to_biological_state": "cyto", "provenance": "inferred",
         "inferred_basis": "made in peri by r1, used in cyto by r2, no transport stated"},
        {"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri", "evidence": "the paper says so",
         "provenance": "extracted"}]
    root = doc(p)
    t = rxs(root)
    inf = t["A import"].find("s:annotation/t:info/t:inferredTransport", NS)
    assert inf.get("label") == "inferred" and "made in peri" in inf.text
    assert t["A import"].find("s:annotation/t:info/t:provenance", NS).get("label") == "inferred"
    assert t["A export"].find("s:annotation/t:info/t:inferredTransport", NS) is None
    assert t["A export"].find("s:annotation/t:info/t:provenance", NS).get("label") == "paper"


# ---- 7. not anchored, not stated --------------------------------------------------------------------------------------------

def test_a_place_that_is_a_default_or_not_stated_says_so():
    p = payload()
    p["biological_states"].append({"name": "__auto_state__", "species": "Escherichia coli", "subcellular_location": "cell"})
    p["processes"]["reactions"] = [rx("stated", ["A"], ["B"]), rx("default", ["B"], ["C"], biological_state="__auto_state__"),
                                   {"name": "silent", "inputs": ["C"], "outputs": ["A"]}]
    root = doc(p)
    basis = {n: r.find("s:annotation/t:info/t:placeBasis", NS).get("basis") for n, r in rxs(root).items()}
    assert basis == {"stated": "stated", "default": "not_stated", "silent": "not_stated"}  # OQ-50 owns the vocabulary: a default state names no place


# ---- 8. same content as the drawing -----------------------------------------------------------------------------------------

def test_mentioned_not_placed_is_a_model_annotation_not_a_species():
    p = payload()
    p["processes"]["reactions"] = [rx("r", ["A"], ["B"])]
    p["mentioned_not_placed"] = [{"name": "P-gp", "entity_type": "protein", "role": "transporter", "reason": "the paper names it; no step uses it",
                                  "evidence": "P-gp is implicated"}]
    root = doc(p)
    assert "P-gp" not in sp_name(root).values()
    x = next(root.iter(TW + "mentioned"))
    assert x.get("name") == "P-gp" and x.get("role") == "transporter" and x.find("t:evidence", NS).text == "P-gp is implicated"
    assert next(root.iter(TW + "mentionedNotPlaced")).get("count") == "1"


def test_one_molecule_in_one_place_is_one_species_whatever_its_roles():
    root = doc(reg_payload())
    seen = [(s.get("name"), s.get("compartment")) for s in root.iter(SB + "species")]
    assert len(seen) == len(set(seen))


# ---- 9. layout --------------------------------------------------------------------------------------------------------------

def test_every_species_and_reaction_has_a_glyph():
    from t2pw.vision import diagram, generate as G
    p = reg_payload()
    p["processes"]["transports"] = [{"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri",
                                     "transporters": [enz("EnzY", role="transporter")], "evidence": "q"}]
    m = build_from_payload(p, {})
    dm, _ = G._dm(p, {})
    ex = X._Exporter(m)
    text = X._Exporter.build(ex, diagram.drawing_geometry(dm)).render()
    st = ex.layout_stats
    assert st["species_without_glyph"] == [] and st["reactions_without_glyph"] == []
    root = ET.fromstring(text.encode("utf-8"))
    assert {r.get("id") for r in root.iter(SB + "reaction")} >= {"r_1", "r_2", "r_3", "t_1"}


# ---- 10. valid --------------------------------------------------------------------------------------------------------------

def test_libsbml_reports_no_error_and_only_the_deliberate_warnings():
    libsbml = pytest.importorskip("libsbml")
    p = reg_payload()
    p["processes"]["reactions"][0].update(stated_stoichiometry={"A": 2}, stoichiometry_evidence="two A", reversible=True, reversible_evidence="both ways")
    p["processes"]["reactions"][1].update(completion=_rhea([_part("input", "B", 0, 1, True), _part("output", "C", 0, 1, True)]))
    d = libsbml.readSBMLFromString(X.sbml_text(build_from_payload(copy.deepcopy(p), {})))
    d.checkConsistency()
    found = {(d.getError(i).getErrorId(), d.getError(i).getSeverity()) for i in range(d.getNumErrors())}
    assert not [e for e, sev in found if sev >= 2]
    assert {e for e, _ in found} <= {80501, 80601}  # no compartment size, no initial amount: deliberate, the paper states neither


def test_a_transport_with_a_transporter_validates_with_no_extra_warning():
    libsbml = pytest.importorskip("libsbml")
    p = payload()
    p["processes"]["transports"] = [{"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri",
                                     "transporters": [enz("EnzY", role="transporter")], "evidence": "q"}]
    d = libsbml.readSBMLFromString(X.sbml_text(build_from_payload(p, {})))
    d.checkConsistency()
    found = {d.getError(i).getErrorId() for i in range(d.getNumErrors())}
    assert found <= {80501, 80601}  # in particular no 10708 (modifier sboTerm) and no 10713 (species sboTerm)
