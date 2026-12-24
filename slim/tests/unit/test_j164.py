"""Job 164: a reversible step's output is not counted as made; no match on a one-letter name; an unchanged molecule is never solid."""
from t2pw_slim.lookup.kegg_look import already_made
from t2pw_slim.lookup.rhea import _compound_for
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def test_a_reversible_steps_written_output_is_not_counted_as_made():
    def step(rid, reversible):
        return Reaction(rid, [Participant("c1")], [Participant("c2")], reversible=reversible)
    assert already_made([step("r1", True)], {"c2"}, set(), False) is None
    assert already_made([step("r1", True), step("r2", None)], {"c2"}, set(), False).id == "r2"


def test_a_one_letter_fold_is_no_name_match():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound("c1", "light", synonyms=["h\u03bd"], evidence=[Evidence(kind="paper")])]
    assert _compound_for(pw, {"name": "H+"}, {}).id != "c1"
    assert _compound_for(pw, {"name": "Light"}, {}).id == "c1"
