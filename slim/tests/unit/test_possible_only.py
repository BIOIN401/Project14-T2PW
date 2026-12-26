import pytest

from t2pw_slim.out import drawing
from t2pw_slim.out.report import summary
from t2pw_slim.out.sbml import write_sbml

from sample import make

libsbml = pytest.importorskip("libsbml")


def test_pathway_with_no_solid_step_still_gets_every_output(tmp_path):  # job 49: a run with only possible steps is kept
    pw = make()
    for s in pw.reactions + pw.transports:
        s.status = "possible"
    assert write_sbml(pw, tmp_path / "p.sbml") == []
    doc = libsbml.readSBMLFromFile(str(tmp_path / "p.sbml"))  # kept: the model dies with its document
    assert doc.getModel().getNumReactions() == 0
    assert drawing.draw(pw, tmp_path) == []
    assert (tmp_path / "pathway.svg").exists()
    c = summary(pw, "ok", "done", "finished", {})["counts"]
    assert c["reactions"] == 0 and c["transports"] == 0 and c["possible_steps"] >= 1
