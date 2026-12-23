"""Job 121: a step that changes nothing is not solid. Literals, no network."""
from t2pw_slim.build import scope
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def test_the_same_compounds_on_both_sides_are_possible_with_and_without_a_subject():
    for name in ("omega biosynthesis", "unnamed"):  # the second has no subject: mark() returns early
        pw = Pathway(name=name, organism="Homo sapiens", compounds=[Compound("c1", "a"), Compound("c2", "b"), Compound("c3", "omega")])
        pw.reactions = [Reaction(f"r{n}", [Participant(x) for x in i], [Participant(x) for x in o], status=s, evidence=[Evidence("paper")])
                        for n, (i, o, s) in enumerate([(["c1"], ["c1"], "stated"), (["c1", "c2"], ["c2", "c1"], "filled"),
                                                       (["c1"], ["c3"], "stated"), (["c1", "c2"], ["c2"], "stated")], 1)]
        for _ in range(2):  # judged again: same answer, noted once
            scope.mark(pw)
            assert [r.status for r in pw.reactions] == ["possible", "possible", "stated", "stated"]
        assert len([n for n in pw.notes if n.about == "r1"]) == 1
        scope.restore(pw)
        assert [r.status for r in pw.reactions] == ["stated", "filled", "stated", "stated"] and not pw.notes
