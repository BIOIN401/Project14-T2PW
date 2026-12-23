"""Job 121: a step that changes nothing is not solid; an entity's synonym never names another entity. Literals, no network."""
from t2pw_slim.build import scope
from t2pw_slim.lookup.reactome import own_names
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw(name, *steps):
    pw = Pathway(name=name, organism="Homo sapiens")
    pw.compounds = [Compound("c1", "a"), Compound("c2", "b"), Compound("c3", "omega")]
    pw.reactions = [Reaction(f"r{n}", [Participant(x) for x in i], [Participant(x) for x in o], status=s, evidence=[Evidence("paper")])
                    for n, (i, o, s) in enumerate(steps, 1)]
    return pw


def test_the_same_compounds_on_both_sides_are_possible_with_and_without_a_subject():
    for name in ("omega biosynthesis", "unnamed"):  # the second has no subject: mark() returns early
        pw = _pw(name, (["c1"], ["c1"], "stated"), (["c1", "c2"], ["c2", "c1"], "filled"), (["c1"], ["c3"], "stated"),
                 (["c1", "c2"], ["c2"], "stated"))
        assert scope.mark(pw) == ["r1", "r2"]
        assert [r.status for r in pw.reactions] == ["possible", "possible", "stated", "stated"]
        assert scope.mark(pw) == ["r1", "r2"] and len([n for n in pw.notes if n.about == "r1"]) == 1  # judged again, noted once
        scope.restore(pw)
        assert [r.status for r in pw.reactions] == ["stated", "filled", "stated", "stated"] and not pw.notes


def test_a_synonym_that_names_another_molecule_is_dropped():
    a = {"name": "x-diene-ol", "chebi": "CHEBI:1", "syns": ["x-diene-ol", "x-diene-3-ol", "x-ene-ol"]}
    b = {"name": "x-ene-ol", "chebi": "CHEBI:2", "syns": ["x-ene-ol", "x-enol"]}
    assert own_names(a, [a, b]) == ["x-diene-3-ol"]
    assert own_names(a, [a, dict(b, chebi="CHEBI:1")]) == ["x-diene-3-ol", "x-ene-ol"]  # one ChEBI id: one molecule
