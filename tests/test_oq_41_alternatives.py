"""OQ-41 round 3: (1) the product owner's ARG2 ruling, (2) ``reversible_evidence`` on a merged reversible step, (3) the biotin transport name.

(1) An enzyme no merged copy's quote names (ARG2 beside ARG1 on the arginase step) STAYS on the step as a marked alternative, with its own
evidence and provenance; the drawing says "alternative" on its line and the SBML writes it as a named, annotated modifier. Required
co-catalysts without an EC are not read as "or". Offline, hand-made payloads, no network, no LLM.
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

NS = "{http://www.w3.org/2000/svg}"
STATES = [{"name": "cytosol state", "species": "Homo sapiens", "subcellular_location": "cytosol"},
          {"name": "cytosolic state", "species": "Homo sapiens", "subcellular_location": "cytosol"}]


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")
    monkeypatch.delenv(R.SWITCH, raising=False)


def ctx(**kw):
    return {"fetcher": None, "cache": Cache(folder=None), "today": "2026-12-11", "chat_fn": None, "offline": True, "state": None, "organism": "", **kw}


def actor(name, ev, prov="extracted", conf=1.0, **kw):
    return {"entity": name, "entity_type": "protein", "role": "catalyst", "evidence": ev, "confidence": conf, "provenance": prov, **kw}


def step(name, enz, ev, st="cytosol state"):
    return {"name": name, "inputs": ["arg"], "outputs": ["orn", "urea"], "enzymes": copy.deepcopy(enz), "modifiers": copy.deepcopy(enz), "biological_state": st, "evidence": ev}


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


# ---- the stage: the enzyme stays, marked, with its evidence and provenance -------------------------------------------------------------------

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


def test_an_unnamed_enzyme_of_an_unknown_class_stays_too_and_one_of_another_class_that_catalyses_a_step_elsewhere_is_taken_out():
    p = arginase(ecs={"ARG1": None, "ARG2": None})
    R.consolidate_reactions(p, ctx())
    _, a2 = arg2_of(p)
    assert a2["alternative"] is True and a2["alternative_basis"] == "ec_not_known"
    p = arginase(ecs={"ARG1": "3.5.3.1", "ARG2": "4.2.1.9"})
    p["processes"]["reactions"].append(dict(step("C to D", [actor("ARG2", "ARG2 does C")], "ARG2 does C", st="cytosol state"), inputs=["C"], outputs=["D"]))
    rep = R.consolidate_reactions(p, ctx())
    assert [x["entity"] for x in p["processes"]["reactions"][0]["enzymes"]] == ["ARG1"] and rep["enzymes"]["dropped"][0]["enzyme"] == "ARG2"
    p = arginase(ecs={"ARG1": "3.5.3.1", "ARG2": "4.2.1.9"})  # another class but it catalyses nothing else: it would catalyse nothing, so it stays
    R.consolidate_reactions(p, ctx())
    assert arg2_of(p)[1]["alternative_basis"] == "other_ec_class_but_catalyses_no_other_step"


def test_co_catalysts_without_an_ec_are_not_read_as_or_unless_a_quote_says_or():
    """Q8 of review 1: CYB5 / CPR with CYP71AV1. Both named by the quotes, no EC: no alternative group. "X or Y" in a quote: a group."""
    two = lambda ev: payload([step("A", [actor("CYP", ev), actor("CPR", ev)], ev), step("A 2", [actor("CYP", ev)], ev, st="cytosolic state")], {"CYP": None, "CPR": None})  # noqa: E731
    p = two("CYP71AV1 and CPR are needed: CYP and CPR oxidise arginine")
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert "enzyme_alternatives" not in r and not any("alternative_group" in a for a in r["enzymes"])
    p = two("arginine is oxidised by CYP or CPR")
    R.consolidate_reactions(p, ctx())
    assert [sorted(g) for g in p["processes"]["reactions"][0]["enzyme_alternatives"]] == [["CPR", "CYP"]]


def test_the_ruling_is_idempotent_and_leaves_one_step():
    p = arginase()
    R.consolidate_reactions(p, ctx())
    once = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert p == once and not rep.get("merged")


# ---- the drawing and the SBML read the mark ---------------------------------------------------------------------------------------------

def test_the_drawing_input_and_the_drawing_say_alternative_on_the_enzyme_line():
    p = arginase()
    R.consolidate_reactions(p, ctx())
    dm, _ = from_payload(p, "T")
    enz = dm["processes"]["reactions"][0]["enzymes"]
    assert len(enz) == 2 and all(e["alternative"]["basis"] for e in enz)
    assert sorted(e["alternative"]["to"][0] for e in enz) == ["ARG1", "ARG2"]  # each one names the other
    for style in ("bands", "cell", "spine"):
        _, svg, m, _ = diagram._draw(dm, style)
        cat = [e for e in m.edges if e.kind == "cat"]
        assert len(cat) == 2 and all(e.badge == "alternative" for e in cat), style
        assert "alternative enzyme of this step" in svg and ">alternative<" in svg, style
        assert diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}, style
    plain = payload([step("ARG1 reaction", [actor("ARG1", "ARG1 hydrolyzes arginine into ornithine and urea")], "ARG1 hydrolyzes arginine into ornithine and urea")],
                    {"ARG1": "3.5.3.1"})
    _, svg, _, _ = diagram._draw(from_payload(plain, "T")[0], "bands")
    assert ">alternative<" not in svg  # an ordinary catalyst gets no mark


def test_the_sbml_has_the_alternative_enzyme_as_a_named_annotated_modifier_with_its_provenance():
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
    assert "ARG2 is an alternative enzyme of this step" in xml
    assert 'name="alternative enzyme: ARG1"' in xml  # the same-class group: ARG1 is one of the two alternatives as well


# ---- reversible_evidence ---------------------------------------------------------------------------------------------------------------------

def both(ev_b, **kw):
    ps = {"MolA": None, "MolB": None}
    a = {"name": "A to B", "inputs": ["MolA"], "outputs": ["MolB"], "enzymes": [{"entity": "E"}], "biological_state": "cytosol state", "evidence": "E makes B from A"}
    b = {"name": "B to A", "inputs": ["MolB"], "outputs": ["MolA"], "enzymes": [{"entity": "E"}], "biological_state": "cytosol state", "evidence": ev_b, **kw}
    p = payload([a, b], {"E": None})
    p["entities"]["compounds"] = [{"name": n, "class": "compound"} for n in ps]
    return p


def test_a_merged_step_the_paper_states_reversible_carries_the_verbatim_quote_as_reversible_evidence():
    quote = "E catalyzes the bidirectional conversion between MolA and MolB"
    p = both(quote)
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert (r["direction"], r["reversible"], r["reversible_evidence"]) == ("<>", True, quote) and r["reversible_basis"].startswith("evidence quote")
    assert p[R.CONSOLIDATION_FIELD]["merged"][0]["reversible_evidence"] == quote
    assert build_from_payload(p, {}).reactions[0].to_raw()["reversible_evidence"] == quote  # survives into the clean model (extras today, KEYS after OQ-70)


def test_reversible_evidence_from_the_paper_text_is_the_sentence_and_a_bare_direction_field_has_none():
    p = both("E makes A from B")
    R.consolidate_reactions(p, ctx(paper_text="The reaction is reversible. MolA and MolB interconvert freely. E converts MolA to MolB, and the reverse, in the cell."))
    (r,) = p["processes"]["reactions"]
    assert r["reversible_evidence"] == "MolA and MolB interconvert freely." and r["reversible_basis"].startswith("paper sentence")
    q = both("E makes A from B", direction="<>")
    R.consolidate_reactions(q, ctx())
    (r,) = q["processes"]["reactions"]
    assert r["reversible"] is True and "reversible_evidence" not in r  # no quote states it: nothing is made up, OQ-70 labels it inferred


def test_two_copies_one_of_which_states_reversible_merge_with_that_copys_quote():
    a = {"name": "A to B", "inputs": ["MolA"], "outputs": ["MolB"], "enzymes": [{"entity": "E"}], "biological_state": "cytosol state", "evidence": "E makes B from A"}
    b = dict(a, name="A to B again", evidence="E interconverts A and B", reversible=True, direction="<>")
    p = payload([a, b], {"E": None})
    p["entities"]["compounds"] = [{"name": n, "class": "compound"} for n in ("MolA", "MolB")]
    R.consolidate_reactions(p, ctx())
    (r,) = p["processes"]["reactions"]
    assert (r["reversible"], r["direction"], r["reversible_evidence"]) == (True, "<>", "E interconverts A and B")


# ---- biotin: the merged transport's name is the kept row's own ------------------------------------------------------------------------------

def test_a_merged_transport_keeps_the_name_of_the_copy_whose_states_the_kept_row_has_not_the_longer_one():
    """The biotin run: 'BioY-mediated biotin uptake' (extracellular -> S. aureus intracellular) and 'BioY-mediated biotin transport'
    (__auto_state__ -> cytoplasmic state) are one transport; the row that stays has the first one's states, so it keeps its name (before
    c084c2c7 the longer 'transport' was picked, a name written for the other copy's states)."""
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
