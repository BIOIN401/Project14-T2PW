"""Job 175: a paper step whose KEGG reaction another solid step already holds is that step again."""
from t2pw_slim.lookup.quote_org import holder
from t2pw_slim.model import Evidence, Participant, Pathway, Reaction


def step(sid, inputs, outputs, **kw):
    return Reaction(sid, [Participant(c) for c in inputs], [Participant(c) for c in outputs], **kw)


def test_holder():
    line = [Evidence(kind="db", db="KEGG", accession="R00001")]
    full = step("r2", ["a", "w"], ["b", "p"], status="filled", evidence=line, place="mitochondrion")
    pw = Pathway(name="x", organism="y")
    pw.reactions = [full]
    assert holder(pw, step("r1", ["a"], ["b"]), "R00001") is full  # no place on one side fits
    assert holder(pw, step("r1", ["a"], ["b"], place="mitochondrion"), "R00001") is full
    assert holder(pw, step("r1", ["a"], ["b"], place="cytosol"), "R00001") is None
    assert holder(pw, step("r1", ["b"], ["a"]), "R00001") is None  # the other way round
    assert holder(pw, step("r1", ["a", "c"], ["b"]), "R00001") is None  # a molecule the holder lacks
    assert holder(pw, step("r1", ["a"], ["b"]), "R00002") is None
    full.status = "possible"
    assert holder(pw, step("r1", ["a"], ["b"]), "R00001") is None
