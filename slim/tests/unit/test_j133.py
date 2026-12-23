"""Job 133: an EC the organism does not have gets no enzyme label beside one it has; the step keeps the EC."""
from t2pw_slim.lookup.kegg_look import keep_ecs, unlabelled
from t2pw_slim.model import Pathway, Reaction


def test_no_fetch_no_removal():
    pw = Pathway(name="x", organism="o", taxon="1")
    gene = {"1.1.1.1": ["g"]}
    assert unlabelled(pw, None, ["2.2.2.2"], gene) == set()  # no EC of the reaction has a gene
    assert unlabelled(pw, None, ["1.1.1.1", "3.3.3.-"], gene) == set()  # a partial EC cannot be asked
    assert unlabelled(Pathway(name="x", organism="o"), None, ["1.1.1.1", "2.2.2.2"], gene) == set()  # no taxon


def test_the_step_keeps_every_ec():
    ecs = ["2.2.2.2", "1.1.1.1"]
    r = Reaction(id="r1", inputs=[], outputs=[], ec=["1.1.1.1"])
    keep_ecs(r, ecs, {"2.2.2.2"}, True)
    assert r.ec == ecs  # a new step: KEGG's order
    old = Reaction(id="r2", inputs=[], outputs=[], ec=["9.9.9.9", "1.1.1.1"])
    keep_ecs(old, ecs, {"2.2.2.2"}, False)
    assert old.ec == ["9.9.9.9", "1.1.1.1", "2.2.2.2"]  # a joined step: what it had stays
