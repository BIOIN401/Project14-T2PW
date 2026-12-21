"""Job 55: the one function that makes a database step solid, and the copy test every rule shares (pure, literal inputs)."""
from t2pw_slim.lookup.kegg_solid import copy_of, make_solid
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def pw() -> Pathway:
    ev = [Evidence(kind="db", db="KEGG", accession="R00001", note="from KEGG map"), Evidence(kind="db", db="KEGG", accession="R00002", note="other")]
    return Pathway(name="x", organism="o", compounds=[Compound(id="c1", name="a", kegg="C00001"), Compound(id="c2", name="b", kegg="C00002")],
                   reactions=[Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="possible", reversible=True, evidence=ev),
                              Reaction(id="r2", inputs=[Participant("c2")], outputs=[Participant("c1")], status="filled")])


def test_make_solid_writes_status_direction_weak_bookkeeping_and_the_note_on_one_evidence():
    p, weak = pw(), set()
    make_solid(p, p.reactions[0], weak, "why", "R00001", "; because")
    r = p.reactions[0]
    assert (r.status, r.reversible) == ("filled", None)
    assert weak == {"r1"} and p.run["weak_direction"] == ["r1"]
    assert [e.note for e in r.evidence] == ["from KEGG map; because", "other"]


def test_copy_of_sees_the_same_step_and_the_step_run_the_other_way():
    p = pw()
    assert copy_of(p, {"c1"}, {"c2"}, [p.reactions[1]])  # r2 runs c2 -> c1: the reverse of c1 -> c2
    assert copy_of(p, {"c1"}, {"c2"}, [p.reactions[0]])
    assert not copy_of(p, {"c1"}, {"c3"}, [p.reactions[0]])
