"""OQ-41 rounds 3 and 4: (1) the product owner's ARG2 ruling, (2) ``reversible_evidence`` and stated stoichiometry on a merged step,
(3) the biotin transport name, (4) a paper-stated enzyme keeps its provenance when copies merge.

(1) An enzyme no merged copy's quote names (ARG2 beside ARG1 on the arginase step) STAYS on the step with its own evidence and provenance. It is
marked an alternative ONLY when it is of the same EC class (to the third level) as a named enzyme; a required co-catalyst (CPR beside CYP71AV1),
an enzyme of unknown or another class, and a bare slash ("CYP71AV1/CPR system") are never "or". The drawing is OQ-60's "or" between the enzymes of
one ``alternative_group``; the SBML writes the enzyme as a named, annotated modifier. Offline, hand-made payloads, no network, no LLM.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import pytest

from t2pw.clean_model.builder import build_from_payload
from t2pw.clean_model.export.sbml import sbml_text
from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_reactions as R
from t2pw.vision import diagram
from t2pw.vision.drawing_model import from_payload

STATES = [{"name": "cytosol state", "species": "Homo sapiens", "subcellular_location": "cytosol"},
          {"name": "cytosolic state", "species": "Homo sapiens", "subcellular_location": "cytosol"}]


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")
    monkeypatch.delenv(R.SWITCH, raising=False)


def ctx(**kw):
    return {"fetcher": None, "cache": Cache(folder=None), "today": "2026-12-12", "chat_fn": None, "offline": True, "state": None, "organism": "", **kw}


def actor(name, ev, prov="extracted", conf=1.0, **kw):
    return {"entity": name, "entity_type": "protein", "role": "catalyst", "evidence": ev, "confidence": conf, "provenance": prov, **kw}


def step(name, enz, ev, st="cytosol state", **kw):
    return {"name": name, "inputs": ["arg"], "outputs": ["orn", "urea"], "enzymes": copy.deepcopy(enz), "modifiers": copy.deepcopy(enz), "biological_state": st, "evidence": ev, **kw}


def payload(reactions, ecs):
    prots = [{"name": n, "class": "protein", **({"ec_numbers": [e], "ec_number": e} if e else {})} for n, e in ecs.items()]
    return {"biological_states": copy.deepcopy(STATES),
            "entities": {"compounds": [{"name": n, "class": "compound"} for n in ("arg", "orn", "urea", "C", "D")], "proteins": prots, "protein_complexes": []},
            "processes": {"reactions": reactions, "transports": [], "interactions": []}, "reaction_order": [r["name"] for r in reactions]}


def arginase(ecs=None, e2="Mitochondrial ARG2 is upregulated and hydrolyzes arginine to ornithine and urea"):
    """Two copies of the arginase step. The second copy also lists ARG2, whose own evidence names it, but neither copy's quote does."""
    return payload([step("ARG1 reaction", [actor("ARG1", "ARG1 hydrolyzes arginine into ornithine and urea")], "ARG1 hydrolyzes arginine into ornithine and urea"),
                    step("ARG1 reaction 2", [actor("ARG1", "ARG1 hydrolyzes arginine into ornithine and urea"), actor("ARG2", e2, prov="inferred", conf=0.9)],
                         "arginine is hydrolysed to ornithine and urea", st="cytosolic state")],
                   ecs or {"ARG1": "3.5.3.1", "ARG2": "3.5.3.1"})


def arg2_of(p):
    (r,) = p["processes"]["reactions"]
    return r, next(a for a in r["enzymes"] if a["entity"] == "ARG2")


# ---- the stage: the enzyme stays, marked when it is of the same class ------------------------------------------------------------------------

def test_an_enzyme_of_the_same_class_that_no_quote_names_stays_as_a_marked_alternative_with_its_provenance():
    p = arginase()
    rep = R.consolidate_reactions(p, ctx())
    r, a2 = arg2_of(p)
    assert sorted(x["entity"] for x in r["enzymes"]) == ["ARG1", "ARG2"]
    assert a2["alternative"] is True and a2["alternative_basis"] == "same_ec_class" and a2["alternative_to"] == ["ARG1"]
    assert a2["evidence"].startswith("Mitochondrial ARG2") and a2["provenance"] == "inferred" and a2["confidence"] == 0.9  # nothing of the row is lost
    assert {x["entity"]: x["alternative_group"] for x in r["enzymes"]} == {"ARG1": 0, "ARG2": 0}  # the same-class group: "ARG1 or ARG2"
    a1 = next(x for x in r["enzymes"] if x["entity"] == "ARG1")
    assert (a1["alternative_to"], a1["alternative_basis"]) == (["ARG2"], "same_ec_class") and "alternative" not in a1  # ARG1 is one of the two, not the rescued one
    assert all(m.get("alternative_group") == 0 for m in r["modifiers"])  # the copy in modifiers carries the mark too
    assert rep["enzymes"]["kept_as_alternative"][0]["enzyme"] == "ARG2" and not rep["enzymes"]["dropped"]
    assert {"flag": "enzyme_not_named_in_evidence", "enzyme": "ARG2", "kept_as": "alternative", "basis": "same_ec_class"} in r["flags"]


@pytest.mark.parametrize("ecs", [{"ARG1": None, "ARG2": None},                       # no EC known
                                 {"ARG1": "3.5.3.1", "ARG2": "4.2.1.9"},             # another class
                                 {"ARG1": "1.14.14.114", "ARG2": "1.6.2.4"}])        # CYP71AV1 and CPR: the true ECs of a required redox partner
def test_an_unnamed_enzyme_of_another_or_unknown_class_stays_on_the_step_and_is_no_alternative(ecs):
    p = arginase(ecs=ecs)
    rep = R.consolidate_reactions(p, ctx())
    r, a2 = arg2_of(p)
    assert not any(k.startswith("alternative") for k in a2) and "enzyme_alternatives" not in r
    assert a2["provenance"] == "inferred" and a2["evidence"].startswith("Mitochondrial ARG2")  # its own row, with its own provenance
    assert any(f.get("flag") == "enzyme_not_named_in_evidence" and f["kept_as"] == "enzyme" for f in r["flags"])
    assert rep["enzymes"]["kept_unnamed"][0]["enzyme"] == "ARG2" and not rep["enzymes"]["kept_as_alternative"] and not rep["enzymes"]["dropped"]
    xml = sbml_text(build_from_payload(p, {}))
    assert "alternative enzyme" not in xml  # nothing in the SBML calls it "or" either


def test_an_unnamed_enzyme_whose_ec_differs_from_the_anchors_is_a_mismatch_not_an_alternative():
    """Brief item 3 (CPS1 on the OTC step) holds for an enzyme no quote names, too."""
    comp = lambda: {"source": "rhea", "rhea_id": "RHEA:5", "orientation": "as_written", "ec": "3.5.3.1", "participants": [], "paper_only": [], "balance": "balanced"}  # noqa: E731
    p = arginase(ecs={"ARG1": "3.5.3.1", "ARG2": "6.3.4.16"})
    for r in p["processes"]["reactions"]:
        r["completion"] = comp()
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert [a["entity"] for a in r["enzymes"]] == ["ARG1"]
    assert any(f.get("flag") == "enzyme_mismatch" and f["enzyme"] == "ARG2" and f["anchor_ec"] == "3.5.3.1" for f in r["flags"])


def test_co_catalysts_without_an_ec_are_not_read_as_or_unless_a_quote_says_or():
    """CYB5 / CPR with CYP71AV1. Both named, no EC: no alternative group; a slash is not "or"; "X or Y" in a quote is."""
    two = lambda ev: payload([step("A", [actor("CYP", ev), actor("CPR", ev)], ev), step("A 2", [actor("CYP", ev)], ev, st="cytosolic state")], {"CYP": None, "CPR": None})  # noqa: E731
    for ev in ("CYP71AV1 and CPR are needed: CYP and CPR oxidise arginine", "The CYP/CPR system oxidises arginine"):
        p = two(ev)
        R.consolidate_reactions(p, ctx())
        (r,) = p["processes"]["reactions"]
        assert "enzyme_alternatives" not in r and not any("alternative_group" in a for a in r["enzymes"]), ev
    p = two("arginine is oxidised by CYP or CPR")
    R.consolidate_reactions(p, ctx())
    assert [sorted(g) for g in p["processes"]["reactions"][0]["enzyme_alternatives"]] == [["CPR", "CYP"]]


def test_the_ruling_is_idempotent_and_leaves_one_step():
    p = arginase()
    R.consolidate_reactions(p, ctx())
    once = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert p == once and not rep.get("merged")


# ---- a paper-stated enzyme keeps its provenance when copies merge (review 2, finding 1) ---------------------------------------------------------

def test_a_merge_keeps_the_better_supported_row_of_an_enzyme_both_copies_state():
    """The kept copy (the one with more actors) carries CYP3A4 as inferred 0.95; the merged-away copy has it extracted 1.0 (irinotecan APC step)."""
    q = "CPT-11 undergoes CYP3A4/5-mediated oxidation to APC"
    p = payload([step("APC", [actor("CYP3A4", q, prov="inferred", conf=0.95), actor("CYP3A5", q)], q),
                 step("APC 2", [actor("CYP3A4", q)], q, st="cytosolic state")], {"CYP3A4": "1.14.14.1", "CYP3A5": "1.14.14.1"})
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    for fld in ("enzymes", "modifiers"):
        a = next(x for x in r[fld] if x["entity"] == "CYP3A4")
        assert (a["provenance"], a["confidence"]) == ("extracted", 1.0), fld
    assert next(x for x in r["enzymes"] if x["entity"] == "CYP3A4").get("alternative_group") == 0  # the mark of the kept row survives the swap
    # the other way round, and a tie keeps the kept row
    p = payload([step("APC", [actor("CYP3A4", q), actor("CYP3A5", q)], q), step("APC 2", [actor("CYP3A4", q, prov="inferred", conf=0.95)], q, st="cytosolic state")],
                {"CYP3A4": "1.14.14.1", "CYP3A5": "1.14.14.1"})
    R.consolidate_reactions(p, ctx())
    assert next(x for x in p["processes"]["reactions"][0]["enzymes"] if x["entity"] == "CYP3A4")["provenance"] == "extracted"


def test_a_merged_transport_keeps_the_better_supported_transporter_row():
    tr = lambda n, fr, to, prov: {"name": n, "cargo": "biotin", "from_biological_state": fr, "to_biological_state": to, "evidence": "q " + n,  # noqa: E731
                                  "transporters": [actor("BioY", "BioY (biotin transporter)", prov=prov, conf=0.95 if prov == "inferred" else 1.0)]}
    p = payload([], {"BioY": None})
    p["biological_states"] = [{"name": "cytosol state", "subcellular_location": "cytosol"}, {"name": "matrix state", "subcellular_location": "mitochondrial matrix"}]
    p["entities"]["compounds"] = [{"name": "biotin", "class": "compound"}]
    p["processes"]["transports"] = [tr("one", "cytosol state", "matrix state", "inferred"), tr("two", "cytosol state", "matrix state", "extracted")]
    R.consolidate_reactions(p, ctx())
    (t,) = p["processes"]["transports"]
    assert [(x["entity"], x["provenance"]) for x in t["transporters"]] == [("BioY", "extracted")]


# ---- the drawing and the SBML read the mark ---------------------------------------------------------------------------------------------

def test_the_drawing_says_or_between_the_alternative_enzymes():
    """OQ-60 draws the "or" from ``alternative_group``; this stage writes it (the vision files here are the integration's)."""
    p = arginase()
    R.consolidate_reactions(p, ctx())
    dm, _ = from_payload(p, "T")
    enz = dm["processes"]["reactions"][0]["enzymes"]
    assert len(enz) == 2 and {e["alternative_group"] for e in enz} == {"0"}
    for style in ("bands", "cell", "spine"):
        _, svg, m, _ = diagram._draw(dm, style)
        cat = [e for e in m.edges if e.kind == "cat"]
        assert len(cat) == 2 and all(e.alt == "0" for e in cat), style
        assert 'data-pc="alt"' in svg, style
        assert diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}, style
    plain = payload([step("ARG1 reaction", [actor("ARG1", "ARG1 hydrolyzes arginine into ornithine and urea")], "ARG1 hydrolyzes arginine into ornithine and urea")],
                    {"ARG1": "3.5.3.1"})
    _, svg, _, _ = diagram._draw(from_payload(plain, "T")[0], "bands")
    assert 'data-pc="alt"' not in svg  # an ordinary catalyst gets no "or"


def test_the_sbml_has_the_alternative_enzyme_as_a_named_annotated_modifier_that_says_why_it_is_there():
    p = arginase()
    R.consolidate_reactions(p, ctx())
    xml = sbml_text(build_from_payload(p, {}))
    root = ET.fromstring(xml)
    mods = [e for e in root.iter() if e.tag.endswith("modifierSpeciesReference")]
    assert len(mods) == 2
    named = [e for e in mods if e.get("name") == "alternative enzyme: ARG2"]
    assert len(named) == 1
    note = next(e for e in named[0].iter() if e.tag.endswith("alternativeEnzyme"))
    assert note.get("basis") == "same_ec_class" and note.get("to") == "ARG1" and note.get("provenance") == "inferred" and note.get("confidence") == "0.9"
    assert "ARG2 is an alternative enzyme of this step to ARG1: no quote of this step names it" in xml and "provenance of the row: inferred" in xml
    assert "is stated for the step" not in xml  # review 2 finding 7: it is the opposite of what is true for ARG2
    assert 'name="alternative enzyme: ARG1"' in xml  # the same-class group: ARG1 is one of the two alternatives as well


# ---- reversible_evidence ---------------------------------------------------------------------------------------------------------------------

def both(ev_b, ev_a="E makes B from A", kw_a=None, **kw):
    a = {"name": "A to B", "inputs": ["MolA"], "outputs": ["MolB"], "enzymes": [{"entity": "E"}], "biological_state": "cytosol state", "evidence": ev_a, **(kw_a or {})}
    b = {"name": "B to A", "inputs": ["MolB"], "outputs": ["MolA"], "enzymes": [{"entity": "E"}], "biological_state": "cytosol state", "evidence": ev_b, **kw}
    p = payload([a, b], {"E": None})
    p["entities"]["compounds"] = [{"name": n, "class": "compound"} for n in ("MolA", "MolB")]
    return p


def test_a_merged_step_the_paper_states_reversible_carries_the_verbatim_quote_as_reversible_evidence():
    quote = "E catalyzes the bidirectional conversion between MolA and MolB"
    p = both(quote)
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert (r["direction"], r["reversible"], r["reversible_evidence"]) == ("<>", True, quote) and r["reversible_basis"].startswith("evidence quote")
    assert p[R.CONSOLIDATION_FIELD]["merged"][0]["reversible_evidence"] == quote
    assert build_from_payload(p, {}).reactions[0].to_raw()["reversible_evidence"] == quote  # survives into the clean model (extras, or KEYS after OQ-70)


def test_reversible_evidence_from_the_paper_text_is_the_sentence():
    p = both("E makes A from B")
    R.consolidate_reactions(p, ctx(paper_text="The reaction is reversible. MolA and MolB interconvert freely. E converts MolA to MolB, and the reverse, in the cell."))
    (r,) = p["processes"]["reactions"]
    assert r["reversible_evidence"] == "MolA and MolB interconvert freely." and r["reversible_basis"].startswith("paper sentence")
    # a bare direction field with no quote anywhere: see the next test (both stated directions stay)


def test_item8_the_quote_a_copy_has_is_carried_whichever_copy_has_the_flag_and_whichever_has_the_quote():
    """Review 2, finding 4 a and b: the first copy has only ``reversible: true``; the second has the quote (as a field, or as its own evidence)."""
    p = both("E makes A from B", kw_a={"reversible": True}, reversible_evidence="A and B interconvert")
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert r["reversible"] is True and r["reversible_evidence"] == "A and B interconvert"
    p = both("E makes A from B", ev_a="E catalyzes a reversible reaction converting A to B", kw_a={"reversible": True})
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert r["reversible"] is True and r["reversible_evidence"] == "E catalyzes a reversible reaction converting A to B"


def test_two_copies_one_of_which_states_reversible_merge_with_that_copys_quote_whichever_is_kept():
    a = {"name": "A to B", "inputs": ["MolA"], "outputs": ["MolB"], "enzymes": [{"entity": "E"}], "biological_state": "cytosol state", "evidence": "E makes B from A"}
    b = dict(a, name="A to B again", evidence="E interconverts A and B", reversible=True, direction="<>")
    for rows in ([a, b], [b, a]):
        p = payload([copy.deepcopy(x) for x in rows], {"E": None})
        p["entities"]["compounds"] = [{"name": n, "class": "compound"} for n in ("MolA", "MolB")]
        R.consolidate_reactions(p, ctx())
        (r,) = p["processes"]["reactions"]
        assert (r["reversible"], r["direction"], r["reversible_evidence"]) == (True, "<>", "E interconverts A and B")
    # review 2, finding 4 c: the kept copy has a bare ``reversible: true``, the merged-away copy has the quote
    k = dict(a, name="A to B bare", reversible=True, enzymes=[{"entity": "E"}, {"entity": "E2"}], evidence="E makes B from A")
    m = dict(a, name="A to B quoted", evidence="the reaction is reversible: E interconverts A and B")
    p = payload([k, m], {"E": None, "E2": None})
    p["entities"]["compounds"] = [{"name": n, "class": "compound"} for n in ("MolA", "MolB")]
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert r["reversible"] is True and r["reversible_evidence"] == "the reaction is reversible: E interconverts A and B"


def test_a_stated_coefficient_of_a_merged_away_copy_is_not_lost():
    """Review 2, finding 6: CPS1 "two ATP" on one copy only."""
    a = {"name": "A to B", "inputs": ["MolA", "ATP"], "outputs": ["MolB"], "enzymes": [{"entity": "E"}, {"entity": "E2"}], "biological_state": "cytosol state", "evidence": "E makes B from A"}
    b = dict(a, name="A to B again", enzymes=[{"entity": "E"}], stated_stoichiometry={"ATP": 2}, stoichiometry_evidence="driven by two ATP molecules")
    p = payload([a, b], {"E": None, "E2": None})
    p["entities"]["compounds"] = [{"name": n, "class": "compound"} for n in ("MolA", "MolB", "ATP")]
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert r["stated_stoichiometry"] == {"ATP": 2} and r["stoichiometry_evidence"] == "driven by two ATP molecules"
    c = dict(a, name="A to B third", stated_stoichiometry={"ATP": 3, "MolA": 2}, stoichiometry_evidence="three ATP and two A")
    p = payload([copy.deepcopy(x) for x in (a, b, c)], {"E": None, "E2": None})
    p["entities"]["compounds"] = [{"name": n, "class": "compound"} for n in ("MolA", "MolB", "ATP")]
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert r["stated_stoichiometry"] == {"ATP": 2, "MolA": 2}  # a value the kept step already states is not overwritten
    assert "two ATP molecules" in r["stoichiometry_evidence"] and "three ATP and two A" in r["stoichiometry_evidence"]


# ---- biotin: the merged transport's name is the kept row's own ------------------------------------------------------------------------------

def test_a_merged_transport_keeps_the_name_of_the_copy_whose_states_the_kept_row_has_not_the_longer_one():
    """The biotin run: 'BioY-mediated biotin uptake' (extracellular -> S. aureus intracellular) and 'BioY-mediated biotin transport'
    (__auto_state__ -> cytoplasmic state) are one transport; the row that stays has the first one's states, so it keeps its name."""
    states = [{"name": "__auto_state__", "subcellular_location": "cell"}, {"name": "extracellular", "subcellular_location": "cell"},
              {"name": "cytoplasmic state", "subcellular_location": "cytoplasm"}, {"name": "S. aureus intracellular", "subcellular_location": "cytoplasm"}]
    tr = lambda n, fr, to: {"name": n, "cargo": "biotin", "from_biological_state": fr, "to_biological_state": to, "transporters": [{"entity": "BioY"}], "evidence": "q " + n}  # noqa: E731
    p = payload([], {"BioY": None})
    p["biological_states"] = states
    p["entities"]["compounds"] = [{"name": "biotin", "class": "compound"}]
    p["processes"]["transports"] = [tr("BioY-mediated biotin uptake", "extracellular", "S. aureus intracellular"),
                                    tr("BioY-mediated biotin transport", "__auto_state__", "cytoplasmic state")]
    rep = R.consolidate_reactions(p, ctx())
    (t,) = p["processes"]["transports"]
    assert t["name"] == "BioY-mediated biotin uptake" and (t["from_biological_state"], t["to_biological_state"]) == ("extracellular", "S. aureus intracellular")
    assert [m["transport"] for m in rep["transports_merged"]] == ["BioY-mediated biotin transport"] and len(t["evidence_quotes"]) == 2  # no row, no quote lost


# ---- round 6 (review 3) -----------------------------------------------------------------------------------------------------------------------

def test_an_unnamed_enzyme_is_the_alternative_only_of_the_named_enzymes_of_its_own_class_not_of_a_required_co_catalyst():
    """CYP71AV1 and CPR are named, CPR is the redox partner of both. CYP76 (the class of CYP71AV1) is the "or" of CYP71AV1 only."""
    ev = "CYP71AV1 and CPR oxidise arginine"
    first = step("A", [actor("CYP71AV1", ev), actor("CPR", ev)], ev)
    second = step("A 2", [actor("CYP71AV1", ev), actor("CYP76", "CYP76 oxidises arginine", prov="inferred", conf=0.9)], "arginine is oxidised", st="cytosolic state")
    p = payload([first, second], {"CYP71AV1": "1.14.14.114", "CPR": "1.6.2.4", "CYP76": "1.14.14.115"})
    rep = R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    cyp76 = next(a for a in r["enzymes"] if a["entity"] == "CYP76")
    cpr = next(a for a in r["enzymes"] if a["entity"] == "CPR")
    assert cyp76["alternative_to"] == ["CYP71AV1"] and not any(k.startswith("alternative") for k in cpr)
    assert rep["enzymes"]["kept_as_alternative"][0]["alternative_to"] == ["CYP71AV1"]
    xml = sbml_text(build_from_payload(p, {}))
    root = ET.fromstring(xml)
    mod = next(e for e in root.iter() if e.tag.endswith("modifierSpeciesReference") and e.get("name") == "alternative enzyme: CYP76")
    note = next(e for e in mod.iter() if e.tag.endswith("alternativeEnzyme"))
    assert note.get("to") == "CYP71AV1"  # the drawing's "or" group is CYP71AV1 and CYP76; CPR is in no "to" anywhere
    assert not any("CPR" in (e.get("to") or "") for e in root.iter() if e.tag.endswith("alternativeEnzyme")) and "alternative enzyme: CPR" not in xml


def test_a_bare_reversible_flag_on_one_copy_does_not_stop_the_search_for_the_papers_sentence():
    p = both("E makes A from B", kw_a={"reversible": True})
    R.consolidate_reactions(p, ctx(paper_text="The conversion of MolA to MolB is reversible."))
    (r,) = p["processes"]["reactions"]
    assert r["reversible"] is True and r["reversible_evidence"] == "The conversion of MolA to MolB is reversible."
    assert r["reversible_basis"].startswith("paper sentence")


def test_a_bare_reversible_flag_with_no_quote_anywhere_keeps_both_stated_directions_flagged():
    """Review 4: A->B and B->A, one copy has only ``reversible: true``/"<>". No quote or paper sentence states it, so no direction is lost: two rows, flagged."""
    for kw in ({"direction": "<>"}, {"reversible": True}):
        p = both("E makes A from B", kw_a=kw)
        R.consolidate_reactions(p, ctx())
        rs = p["processes"]["reactions"]
        assert len(rs) == 2 and not any("reversible_evidence" in r for r in rs)
        assert all(any(f.get("flag") == "stated_in_both_directions" for f in r["flags"]) for r in rs)
        assert not any(m.get("item") == 8 for m in p.get(R.CONSOLIDATION_FIELD, {}).get("merged", []))
