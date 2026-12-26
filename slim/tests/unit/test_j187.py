"""Job 187: a solid step that repeats another joins it, so one reaction is not solid twice."""
from t2pw_slim.build.rejoin import join_repeats
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction

A, B = "AAAAAAAAAAAAAA-BBBBBBBBBB-", "CCCCCCCCCCCCCC-DDDDDDDDDD-"


def step(sid, inputs, outputs, **kw):
    return Reaction(sid, [Participant(c) for c in inputs], [Participant(c) for c in outputs], status="filled", **kw)


def db(acc, name="KEGG"):
    return Evidence(kind="db", db=name, accession=acc)


def run(*steps, proteins=()):
    pw = Pathway(name="x", organism="y", proteins=list(proteins), reactions=list(steps))
    pw.compounds = [Compound("a", "alpha", inchikey=A + "N"), Compound("a1", "alpha ion", inchikey=A + "M"), Compound("b", "beta"),
                    Compound("c", "gamma"), Compound("d", "delta"), Compound("w", "water", side=True)]
    join_repeats(pw)
    return pw


def ids(pw):
    return [r.id for r in pw.reactions]


def test_two_charge_forms_and_places_that_fit():
    pw = run(step("r1", ["a"], ["b"], place="plastid"), step("r2", ["a1", "w"], ["b"], place="chloroplast_stroma"))
    assert ids(pw) == ["r1"]
    assert [p.ref for p in pw.reactions[0].inputs] == ["a", "w"] and pw.reactions[0].place == "chloroplast_stroma"
    assert "a1" not in [c.id for c in pw.compounds]


def test_a_guessed_inner_place_does_not_override_a_stated_one():
    pw = run(step("r1", ["a"], ["b"], place="plastid"), step("r2", ["a"], ["b"], place="chloroplast_stroma", place_inferred=True))
    assert ids(pw) == ["r1"] and (pw.reactions[0].place, pw.reactions[0].place_inferred) == ("plastid", False)


def test_kept_apart():
    two = lambda **kw: (step("r1", ["a"], ["b"], **kw), step("r2", ["a"], ["b"]))  # noqa: E731
    assert ids(run(step("r1", ["a"], ["b"], place="cytosol"), step("r2", ["a"], ["b"], place="mitochondrion"))) == ["r1", "r2"]
    assert ids(run(step("r1", ["a"], ["b"]), step("r2", ["b"], ["a"]))) == ["r1", "r2"]  # the other way round
    assert ids(run(*two(evidence=[db("R00001")])[:1], step("r2", ["a"], ["b"], evidence=[db("R00002")]))) == ["r1", "r2"]
    enzymes = [Protein("p1", "e1", ec=["1.1.1.1"]), Protein("p2", "e2", ec=["2.2.2.2"])]
    assert ids(run(step("r1", ["a"], ["b"], enzymes=["p1", "p2"]), step("r2", ["a"], ["b"], enzymes=["p1"]), proteins=enzymes)) == ["r1", "r2"]
    # no place, and a step of two places it could be: it joins neither
    assert ids(run(step("r1", ["a"], ["b"], place="cytosol"), step("r2", ["a"], ["b"], place="mitochondrion"),
                   step("r3", ["a"], ["b"]))) == ["r1", "r2", "r3"]


def test_no_join_of_two_kegg_molecules_or_of_a_step_with_a_molecule_on_both_sides():
    pw = Pathway(name="x", organism="y", reactions=[step("r1", ["a"], ["b"]), step("r2", ["a"], ["c"])])
    pw.compounds = [Compound("a", "alpha"), Compound("b", "cellulose", inchikey=A + "N", kegg="C00760"),
                    Compound("c", "callose", inchikey=A + "N", kegg="C00965")]
    join_repeats(pw)
    assert ids(pw) == ["r1", "r2"] and len(pw.compounds) == 3
    both = step("r2", ["a", "c"], ["b", "c"], evidence=[db("R00001")])
    assert ids(run(step("r1", ["a"], ["b"], evidence=[db("R00001")]), both)) == ["r1", "r2"]


def test_short_copy_needs_the_same_record():
    full = step("r2", ["a", "c"], ["b", "d"], evidence=[db("R00001")])
    assert ids(run(step("r1", ["a"], ["b"]), full)) == ["r1", "r2"]
    assert ids(run(step("r1", ["a"], ["b"], evidence=[db("R00001")]), step("r2", ["a", "c"], ["b", "d"], evidence=[db("R00001")]))) == ["r2"]
    lumped = step("r2", ["a"], ["b", "d"], evidence=[db("R00001"), db("R00002")])
    assert ids(run(step("r1", ["a"], ["b"], evidence=[db("R00001")]), lumped)) == ["r1", "r2"]


def test_a_database_inner_place_is_the_more_exact_one():
    pw = run(step("r1", ["a"], ["b"], place="plastid"), step("r2", ["a"], ["b"], place="chloroplast_stroma", place_inferred=True, place_from="Plant Reactome X"))
    assert ids(pw) == ["r1"] and pw.reactions[0].place == "chloroplast_stroma"
