import pytest

from t2pw_slim.model import Check, Participant, Reaction
from t2pw_slim.out.sbml import write_sbml

from sample import make

libsbml = pytest.importorskip("libsbml")


def test_sbml_is_consistent_and_keeps_everything(tmp_path):
    pw = make()
    pw.checks.append(Check(name="chebi_disagrees", about="c2", verdict="flag", source="chebi", detail="name differs"))
    problems = write_sbml(pw, tmp_path / "p.sbml")
    assert problems == []
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))
    m = doc.getModel()
    assert m.getNumReactions() == 2  # r1 and t1
    names = {m.getSpecies(i).getName() for i in range(m.getNumSpecies())}
    assert {"A", "B", "enzyme A"} <= names
    text = (tmp_path / "p.sbml").read_text()
    assert "CHEBI:1" in text and "chebi_disagrees" in text and "No database id found" in text
    r1 = m.getReaction("r1")
    assert r1.getNumModifiers() == 2  # enzyme and inhibitor
    assert r1.getProduct(0).getStoichiometry() == 2.0


def test_possible_steps_left_out(tmp_path):
    pw = make()
    pw.reactions.append(Reaction(id="r2", inputs=[Participant("c2")], outputs=[Participant("c1")], status="possible"))
    write_sbml(pw, tmp_path / "p.sbml")
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    m = doc.getModel()
    assert m.getReaction("r2") is None


def test_steps_that_change_nothing_left_out(tmp_path):
    pw = make()
    pw.reactions.append(Reaction(id="r2", inputs=[Participant("c1")], outputs=[Participant("c1")]))  # same compound both sides
    pw.reactions.append(Reaction(id="r3", inputs=[Participant("c1")], outputs=[]))  # empty side
    write_sbml(pw, tmp_path / "p.sbml")
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    m = doc.getModel()
    assert m.getReaction("r1") is not None and m.getReaction("r2") is None and m.getReaction("r3") is None


def test_regulation_on_a_protein(tmp_path):
    from t2pw_slim.model import Regulation

    pw = make()
    pw.regulations.append(Regulation(id="g2", regulator="c1", target="p1", effect="activates"))
    write_sbml(pw, tmp_path / "p.sbml")  # p1 works in one step: a modifier of that step
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    m = doc.getModel()
    assert m.getReaction("r1").getNumModifiers() == 3
    pw.reactions.append(Reaction(id="r2", inputs=[Participant("c2")], outputs=[Participant("c1")], enzymes=["p1"]))
    write_sbml(pw, tmp_path / "p.sbml")  # two steps and none named: a note on the protein, on no step
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    m = doc.getModel()
    assert m.getReaction("r1").getNumModifiers() == 2 and m.getReaction("r2").getNumModifiers() == 1
    assert "A activates this protein" in (tmp_path / "p.sbml").read_text()


def test_regulation_of_a_protein_with_no_step_is_a_model_note(tmp_path):
    from t2pw_slim.model import Protein, Regulation

    pw = make()
    pw.proteins.append(Protein(id="p2", name="sensor"))
    pw.regulations.append(Regulation(id="g2", regulator="c1", target="p2", effect="inhibits"))
    write_sbml(pw, tmp_path / "p.sbml")
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    m = doc.getModel()
    assert "A inhibits sensor; sensor works in no written step" in m.getNotesString()


def test_unknown_direction_is_said(tmp_path):
    pw = make()
    pw.reactions = [Reaction(id=f"r{i}", inputs=[Participant("c1")], outputs=[Participant("c2")], reversible=v)
                    for i, v in enumerate((None, True, False))]
    assert write_sbml(pw, tmp_path / "p.sbml") == []
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    m = doc.getModel()
    assert ["can also run backwards" in m.getReaction(f"r{i}").getNotesString() for i in range(3)] == [True, False, False]
    assert [m.getReaction(f"r{i}").getReversible() for i in range(3)] == [False, True, False]
