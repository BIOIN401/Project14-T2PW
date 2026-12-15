"""The test-set scorer and the gold maker (tests/set/), on tiny hand-made inputs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
from make_gold import read_sbml  # noqa: E402
from score import score  # noqa: E402

SBML = """<?xml version="1.0"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="m" name="Toy">
<listOfSpecies>
 <species id="s1" name="Shikimate"/><species id="s2" name="Shikimate 3-phosphate"/>
 <species id="s3" name="ATP"/><species id="s4" name="ADP"/><species id="e1" name="Shikimate kinase"/>
 <species id="s5" name="Chorismate"/>
</listOfSpecies>
<listOfReactions>
 <reaction id="r1"><listOfReactants><speciesReference species="s1"/><speciesReference species="s3"/></listOfReactants>
  <listOfProducts><speciesReference species="s2"/><speciesReference species="s4"/></listOfProducts>
  <listOfModifiers><modifierSpeciesReference species="e1"/></listOfModifiers></reaction>
 <reaction id="r2"><listOfReactants><speciesReference species="s2"/></listOfReactants>
  <listOfProducts><speciesReference species="s5"/></listOfProducts></reaction>
</listOfReactions></model></sbml>"""


def test_gold_from_sbml_and_score(tmp_path):
    (tmp_path / "t.sbml").write_text(SBML)
    gold = dict(read_sbml(tmp_path / "t.sbml"), pw="PW1")
    assert len(gold["steps"]) == 2 and gold["steps"][0]["enzymes"] == ["Shikimate kinase"]
    run = {"compounds": [{"id": "c1", "name": "shikimate"}, {"id": "c2", "name": "Shikimate-3-phosphate"},
                         {"id": "c3", "name": "ATP"}, {"id": "c4", "name": "ADP"}],
           "reactions": [{"id": "r1", "inputs": [{"ref": "c1"}, {"ref": "c3"}],
                          "outputs": [{"ref": "c2"}, {"ref": "c4"}]}]}
    res = score(run, gold)
    assert res["found"] == 1 and res["of"] == 2 and res["passed"]


def test_currency_alone_does_not_match():
    gold = {"steps": [{"inputs": ["ATP", "X"], "outputs": ["ADP", "Y"]}]}
    run = {"compounds": [{"id": "a", "name": "ATP"}, {"id": "b", "name": "ADP"}],
           "reactions": [{"id": "r", "inputs": [{"ref": "a"}], "outputs": [{"ref": "b"}]}]}
    assert score(run, gold)["found"] == 0
