"""Job 219: a dashed step that is a solid step once more is folded into it."""
from t2pw_slim.build.rejoin import join_repeats
from t2pw_slim.model import Check, Compound, Evidence, Participant, Pathway, Protein, Regulation, Reaction


def step(sid, inputs, outputs, status="filled", **kw):
    return Reaction(sid, [Participant(c) for c in inputs], [Participant(c) for c in outputs], status=status, **kw)


def dashed(inputs=("a",), outputs=("b",), **kw):
    return step("r2", list(inputs), list(outputs), status="possible", **kw)


def run(*steps):
    pw = Pathway(name="x", organism="y", reactions=list(steps),
                 proteins=[Protein("p1", "e1", ec=["1.1.1.1"]), Protein("p2", "e2")])
    pw.compounds = [Compound("a", "alpha"), Compound("b", "beta"), Compound("w", "water", side=True),
                    Compound("u", "UTP", side=True)]
    pw.regulations = [Regulation("g1", "u", "r2", "inhibits")]
    pw.checks = [Check("gaps", "r2", "flag", "rule"), Check("paper", "r2", "pass", "llm")]
    join_repeats(pw)
    return pw


def test_folded_and_the_solid_step_unchanged():
    ev = Evidence(kind="paper", paper="P", quote="q")
    pw = run(step("r1", ["a", "w"], ["b"], place="plastid", enzymes=["p1"], ec=["1.1.1.1"]), dashed(evidence=[ev]))
    r, = pw.reactions
    assert (r.status, r.place, r.enzymes, r.ec, [p.ref for p in r.inputs]) == ("filled", "plastid", ["p1"], ["1.1.1.1"], ["a", "w"])
    assert r.evidence == [ev] and pw.regulations[0].target == "r1"
    assert pw.run["rejoined"][0]["joined"] == "r2"
    assert [(c.name, c.about) for c in pw.checks] == [("paper", "r1")]


def test_kept_apart():
    kept = lambda solid, other: [r.id for r in run(solid, other).reactions] == ["r1", "r2"]  # noqa: E731
    assert kept(step("r1", ["a"], ["b"]), dashed(("b",), ("a",)))  # the other way round
    assert kept(step("r1", ["a"], ["b"]), dashed(("a", "u"), ("b",)))  # a co-substrate the solid step lacks
    assert kept(step("r1", ["a"], ["b"], enzymes=["p1"]), dashed(enzymes=["p2"]))  # another enzyme, nothing ties them
    assert kept(step("r1", ["a"], ["b"], place="cytosol"), dashed(place="plastid"))
