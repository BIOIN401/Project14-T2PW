"""Job 164: a reversible step's output is not counted as made; no match on a one-letter name; an unchanged molecule is never solid."""
from t2pw_slim.build.scope import unchanged
from t2pw_slim.lookup.kegg_look import already_made
from t2pw_slim.lookup.rhea import _compound_for
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def test_a_reversible_steps_written_output_is_not_counted_as_made():
    def step(rid, reversible):
        return Reaction(rid, [Participant("c1")], [Participant("c2")], reversible=reversible)
    assert already_made([step("r1", True)], {"c2"}, set(), False) is None
    assert already_made([step("r1", True), step("r2", None)], {"c2"}, set(), False).id == "r2"


def test_an_unsure_map_steps_output_is_not_counted_until_the_step_is_filled():
    def step(rid, status):
        return Reaction(rid, [Participant("c1")], [Participant("c2")], status=status)
    for status in ("possible", "stated"):  # stated: a paper step the unsure map step joined
        assert already_made([step("r1", status)], {"c2"}, set(), False, ["r1"]) is None
        assert already_made([step("r1", status)], {"c2"}, set(), False).id == "r1"
    assert already_made([step("r1", "filled")], {"c2"}, set(), False, ["r1"]).id == "r1"


def test_a_one_letter_fold_is_no_name_match():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound("c1", "light", synonyms=["h\u03bd"], evidence=[Evidence(kind="paper")])]
    assert _compound_for(pw, {"name": "H+"}, {}).id != "c1"
    assert _compound_for(pw, {"name": "Light"}, {}).id == "c1"


def test_a_molecule_on_both_sides_with_no_other_conversion_changes_nothing():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound("s", "substrate", chebi="CHEBI:1", formula="C3H6O"), Compound("p", "product", chebi="CHEBI:2", formula="C2H6O"),
                    Compound("k", "cofactor", chebi="CHEBI:3"), Compound("f", "flavin", chebi="CHEBI:5", formula="C4H8O"),
                    Compound("ox", "oxidized carrier"), Compound("red", "reduced carrier"),
                    Compound("n", "polymer", chebi="CHEBI:4", formula="(C6H10O5)n.H2O"),
                    *(Compound(x, x) for x in ("ATP", "H2O", "ADP", "phosphate"))]
    step = lambda a, b: Reaction("r", [Participant(x) for x in a.split()], [Participant(x) for x in b.split()])
    assert unchanged(pw, step("p ox", "p red"))  # only a carrier beside the molecule changes
    assert not unchanged(pw, step("f s", "p f"))  # a catalyst beside a conversion
    assert not unchanged(pw, step("s n", "n p"))  # a growing chain
    assert not unchanged(pw, step("k ox", "k red"))  # no formula: it may be a polymer
    assert not unchanged(pw, step("ox", "red"))  # carriers alone
    assert not unchanged(pw, step("s", "p"))
    assert not unchanged(pw, step("s ATP H2O", "s ADP phosphate"))  # a pump written as a reaction
