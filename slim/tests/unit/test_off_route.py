"""checks/off_route.py (job 46, ERRORS D10): pure function on a literal pathway."""
from t2pw_slim.checks.off_route import off_route
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

P = [Evidence(kind="paper", paper="PMID:1", quote="x")]
DB = [Evidence(kind="paper", paper="PMID:1", quote="x"), Evidence(kind="db", db="KEGG", accession="R00001")]


def _pw(extra: Reaction) -> Pathway:
    names = ["D-Galactose", "Gal-1-P", "Gal-X", "GlcA", "GlcA-1-P", "UDP-GlcA"]
    pw = Pathway(name="D-galactose degradation", organism="Arabidopsis thaliana",
                 compounds=[Compound(id=f"c{i}", name=n, chebi=f"CHEBI:{i}") for i, n in enumerate(names, 1)])
    step = lambda i, a, b, scope="core": Reaction(id=f"r{i}", inputs=[Participant(a)], outputs=[Participant(b)], evidence=P, scope=scope)  # noqa: E731
    pw.reactions = [step(1, "c1", "c2"), step(2, "c2", "c3", "neighbour"),  # on the route, side branch that leaves it
                    step(3, "c4", "c5", "neighbour"), step(4, "c5", "c6", "neighbour"), extra]
    return pw


def test_chain_off_the_route_is_made_possible_and_a_side_branch_stays():
    pw = _pw(Reaction(id="r5", inputs=[Participant("c1")], outputs=[Participant("c3")], evidence=P, scope="core"))
    assert set(off_route(pw)) == {"r3", "r4"}


def test_database_evidence_and_core_label_keep_a_step():
    pw = _pw(Reaction(id="r5", inputs=[Participant("c4")], outputs=[Participant("c5")], evidence=DB, scope="neighbour"))
    pw.reactions[2].evidence = DB
    assert set(off_route(pw)) == {"r4"}  # r3 and r5 hold a database record, r4 does not
    pw.reactions[3].scope = "core"
    assert off_route(pw) == {}  # a core step makes the chain part of the route


def test_name_that_is_no_compound_uses_the_core_steps_as_the_route():
    pw = _pw(Reaction(id="r5", inputs=[Participant("c1")], outputs=[Participant("c3")], evidence=P))
    pw.name = "Glycolysis"  # no compound by that name: the solid core step r1 is the route, r3 and r4 are off it
    assert set(off_route(pw)) == {"r3", "r4"}


def test_empty_route_changes_nothing():
    pw = _pw(Reaction(id="r5", inputs=[Participant("c4")], outputs=[Participant("c6")], evidence=P, scope="neighbour"))
    for r in pw.reactions[:2]:
        r.status = "possible"  # no solid core step and no solid step at the target: the route is empty
    assert off_route(pw) == {}


def test_a_rhea_record_does_not_keep_a_step():
    pw = _pw(Reaction(id="r5", inputs=[Participant("c1")], outputs=[Participant("c3")], evidence=P))
    pw.reactions[2].evidence = P + [Evidence(kind="db", db="Rhea", accession="RHEA:1")]
    assert set(off_route(pw)) == {"r3", "r4"}


def _goal_of(title, *names, **kw):  # job 445
    from t2pw_slim.checks.off_route import _goal
    pw = Pathway(name=title, organism="x", compounds=[Compound(id=f"c{i}", name=n, **kw) for i, n in enumerate(names)])
    return _goal(pw)


def test_goal_takes_the_forms_of_the_target_and_nothing_longer():
    names = ("gamma-Tocopherol", "(R,R)-alpha-tocopherol", "tocopherolquinone", "UDP-tocopherol", "tocopherol")
    assert _goal_of("Tocopherol biosynthesis", *names) == {"c0", "c1", "c4"}


def test_a_bare_letter_prefix_is_no_form_and_a_class_is_no_form():
    assert _goal_of("Glutathione biosynthesis", "R-S-Glutathione", "S-glutathione", "Glutathione") == {"c2"}
    assert _goal_of("Tocopherol biosynthesis", "gamma-tocopherol", is_class=True) == set()


def test_the_target_keeps_its_own_prefix():
    assert _goal_of("beta-Alanine metabolism", "L-Alanine", "beta-alanine") == {"c1"}


def test_a_synonym_is_no_form():
    from t2pw_slim.checks.off_route import _goal
    pw = Pathway(name="Cholesterol biosynthesis", organism="x", compounds=[Compound(id="c0", name="lathosterol", synonyms=["gamma-Cholesterol"])])
    assert _goal(pw) == set()
