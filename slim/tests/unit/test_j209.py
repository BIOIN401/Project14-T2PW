import pytest

from t2pw_slim.model import Participant, Place, Reaction, Transport
from t2pw_slim.out.sbml import write_sbml

from sample import make

libsbml = pytest.importorskip("libsbml")


def _species_of_b(tmp_path, first, second, transport=None):
    pw = make()
    pw.places += [Place(key=k, name=k) for k in (first, second) if pw.place(k) is None]
    pw.reactions = [Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], place=first),
                    Reaction(id="r2", inputs=[Participant("c2")], outputs=[Participant("c1")], place=second)]
    pw.regulations, pw.transports = [], [transport] if transport else []
    assert write_sbml(pw, tmp_path / "p.sbml") == []
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    m = doc.getModel()
    return sorted(m.getSpecies(i).getCompartment() for i in range(m.getNumSpecies()) if m.getSpecies(i).getName() == "B")


def test_a_part_and_its_organelle_are_one_species(tmp_path):
    assert _species_of_b(tmp_path, "chloroplast_stroma", "plastid") == ["comp_plastid"]
    assert "Written in the organelle around it (plastid)" in (tmp_path / "p.sbml").read_text("utf-8")


def test_a_part_alone_keeps_its_name(tmp_path):
    assert _species_of_b(tmp_path, "chloroplast_stroma", "chloroplast_stroma") == ["comp_chloroplast_stroma"]


def test_two_places_and_an_outer_membrane_stay_two(tmp_path):
    assert len(_species_of_b(tmp_path, "cytosol", "plastid")) == 2
    assert len(_species_of_b(tmp_path, "chloroplast_outer_membrane", "plastid")) == 2


def test_a_cargo_moved_between_the_two_stays_two(tmp_path):
    t = Transport(id="t1", cargo=["c2"], from_place="plastid", to_place="chloroplast_stroma")
    assert len(_species_of_b(tmp_path, "chloroplast_stroma", "plastid", t)) == 2
