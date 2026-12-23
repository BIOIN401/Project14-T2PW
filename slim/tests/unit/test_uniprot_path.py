"""Job 98: UniProt's pathway line, pure functions on literal inputs."""
from t2pw_slim.build import scope
from t2pw_slim.lookup.uniprot_path import as_file, directions, names, pick, subjects
from t2pw_slim.lookup.uniprot_go import reactions
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def test_a_step_line_whose_heading_is_a_subject_of_the_name_and_does_not_run_the_other_way():
    line = "Amino-acid biosynthesis; L-omega biosynthesis; L-omega from L-alpha: step 1/2"
    assert names("Omega Biosynthesis", line) and names("Omega Metabolism", line) and names("Sigma and Omega Metabolism", line)
    assert not names("Omega Degradation", line) and not names("Omega Alcohol Metabolism", line)
    assert names("Omega Degradation III", "Carbohydrate degradation; (S)-omega degradation via x pathway; y from omega: step 1/1")
    assert subjects("1,6-Anhydro-omegic Acid Degradation and Sigmas Catabolism") == {"1,6-anhydro-omegic acid", "sigmas"}


def test_a_line_with_no_step_and_a_class_heading_are_not_taken():
    assert not names("Omega Biosynthesis", "Amino-acid biosynthesis; L-omega biosynthesis")
    assert not names("Omega Biosynthesis", "Omega metabolism; sigma biosynthesis; sigma from alpha: step 1/1")


def _rx(rhea, left, right, ways=()):
    c = {"reaction": {"name": f"{left} = {right}", "reactionCrossReferences": [{"database": "Rhea", "id": rhea}]},
         "physiologicalReactions": [{"directionType": w} for w in ways]}
    return reactions([{"genes": [{"geneName": {"value": "g"}}], "comments": [c]}])[0][0]


def test_the_activity_of_the_route_is_taken_and_turned_to_run_from_substrate_to_product():
    line = "c; omega degradation; sigma from omega: step 1/1"
    general, own = _rx("RHEA:1", "x", "y"), _rx("RHEA:2", "sigma + H2O", "omega")
    assert pick([general, own], line) == (own, True)
    assert pick([general, _rx("RHEA:4", "a", "b")], line) == (general, None)  # no route end: no direction
    both = _rx("RHEA:3", "sigma", "omega", ("left-to-right", "right-to-left"))
    assert pick([_rx("RHEA:3", "sigma", "omega", ("left-to-right",))], line)[1] is False  # UniProt's direction wins
    assert pick([_rx("RHEA:3", "omega", "sigma", ("right-to-left",))], line)[1] is True
    assert both["turned"] is None
    wide, own_step = _rx("RHEA:5", "an x", "a y"), _rx("RHEA:6", "p", "q")
    assert pick([wide, own_step], line, ({"p"}, {"q"}))[0] == own_step and pick([wide, own_step], line, (set(), set()))[0] == wide


def test_an_undecided_step_takes_its_direction_from_the_step_before_or_after_in_the_route():
    line = lambda n, route="x": f"c; {route} biosynthesis; e from a: step {n}/4"
    steps = {1: (line(1), ["a", "ATP"], ["b", "ADP"], False), 2: (line(2), ["c", "ADP"], ["b", "ATP"], None),
             3: (line(3), ["d"], ["c"], None), 4: (line(4), ["d"], ["e"], False), 5: (line(2, "y"), ["b"], ["f"], None)}
    assert directions(steps) == {1: False, 2: True, 3: True, 4: False, 5: None}  # 5: another route, nothing decides it
    after = {1: (line(1), ["b"], ["a"], None), 2: (line(2), ["b"], ["c"], False)}
    assert directions(after)[1] is True  # from the next step alone
    assert directions({1: (line(1), ["a"], ["b"], False), 2: (line(2), ["b"], ["c"], None), 3: (line(3), ["b"], ["d"], False)})[2] is None


def test_a_step_only_a_pathway_line_backs_is_held_to_the_link_rule_even_with_no_subject():
    pw = Pathway(name="Sigma and Tau Metabolism of Things", organism="x")
    pw.compounds = [Compound(f"c{i}", n) for i, n in enumerate("a b d e f g".split(), 1)]
    def step(i, a, b, db, note):
        return Reaction(f"r{i}", [Participant(a)], [Participant(b)], status="filled", evidence=[Evidence("db", db=db, note=note)])
    line = "UniProt pathway line of g: x"
    pw.reactions = [step(1, "c1", "c2", "Reactome", "a frame step"), step(2, "c2", "c3", "Rhea", line), step(3, "c4", "c5", "Rhea", line)]
    assert scope.mark(pw) == ["r3"] and pw.reactions[1].why.startswith("it joins step r1 through b")
    pw.reactions[2].evidence.append(Evidence("paper", paper="p", quote="q"))
    assert scope.mark(pw) == []


def test_side_molecules_are_written_as_the_file_writes_them():
    side = ["(+)-aristolochene", "NH4(+)", "H(+)", "NADP(+)"]
    assert as_file(side, ["L-threonine", "Ammonia", "H+"]) == ["(+)-aristolochene", "Ammonia", "H+", "NADP+"]
