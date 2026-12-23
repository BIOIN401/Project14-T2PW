"""Job 125: the molecules of two rival database records are never added into one step. Literals, no network."""
from t2pw_slim.build.merge import Merger
from t2pw_slim.build.rejoin import merge_steps
from t2pw_slim.llm.schema import Enzyme, Part, Step
from t2pw_slim.lookup import rhea
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _add(m, ins, outs, acc, kind="db"):
    return m.add_step(Step(kind="reaction", inputs=[Part(n, None) for n in ins], outputs=[Part(n, None) for n in outs],
                           enzymes=[Enzyme(f"kinase {acc}", None, None)], place=None, from_place=None, to_place=None, cargo=[],
                           reversible=None, certainty="stated", quote="", scope="core"), Evidence(kind=kind, accession=acc))


def _sides(pw, r):
    return [[pw.compound(p.ref).name for p in ps] for ps in (r.inputs, r.outputs)]


def test_two_database_records_with_other_cofactors_do_not_add_up():
    for kind, want in (("db", [["a", "ATP"], ["b", "ADP"]]), ("paper", [["a", "ATP", "GTP"], ["b", "ADP", "GDP"]])):
        pw = Pathway(name="x", organism="y")
        m = Merger(pw, [])
        _add(m, ["a", "ATP"], ["b", "ADP"], "one", kind)
        r = _add(m, ["a", "GTP"], ["b", "GDP"], "two")
        assert len(pw.reactions) == 1 and _sides(pw, r) == want
        assert len(r.evidence) == 2 and len(r.enzymes) == (1 if kind == "db" else 2)  # sources join; job 130: enzymes follow the molecules
    pw = Pathway(name="x", organism="y")  # one record only says more (and water says nothing): they still add up
    m = Merger(pw, [])
    _add(m, ["a"], ["b", "H+"], "one")
    assert _sides(pw, _add(m, ["a", "ATP", "H2O"], ["b"], "two")) == [["a", "ATP", "H2O"], ["b", "H+"]]


def test_the_later_join_keeps_the_first_records_molecules():
    pw = Pathway(name="x", organism="y")
    m = Merger(pw, [])
    _add(m, ["a", "NADH"], ["b", "NAD+"], "one")
    r = _add(m, ["c", "GTP"], ["b"], "two")
    a, c = pw.compounds[0], next(x for x in pw.compounds if x.name == "c")
    r.inputs[0].ref = a.id  # as after an id join: "c" was "a" under another name
    pw.compounds.remove(c)
    assert len(merge_steps(pw)) == 1 and _sides(pw, pw.reactions[0]) == [["a", "NADH"], ["b", "NAD+"]]


def test_the_steps_own_rhea_record_replaces_the_rival_cofactors():
    for kind, want in (("db", [["a", "GTP"], ["b", "GDP", "H+"]]), ("paper", [["a", "ATP", "GTP"], ["b", "ADP", "GDP", "H+"]])):
        pw = Pathway(name="x", organism="y", compounds=[Compound(id=i, name=n) for i, n in (("c1", "a"), ("c2", "ATP"), ("c3", "b"), ("c4", "ADP"))])
        r = Reaction(id="r1", inputs=[Participant("c1"), Participant("c2")], outputs=[Participant("c3"), Participant("c4")], evidence=[Evidence(kind=kind)])
        ins = [{"name": "a", "molid": "chebi:1"}, {"name": "GTP", "molid": "chebi:37565"}]
        outs = [{"name": "b", "molid": "chebi:2"}, {"name": "GDP", "molid": "chebi:58189"}, {"name": "H+", "molid": "chebi:15378"}]
        best = {"hit": {"rhea_id": "RHEA:1", "equation": ""}, "orientation": "forward", "in_side": ins, "out_side": outs,
                "matched": {("in", "c1"): 0, ("out", "c3"): 0}}
        rhea.apply(pw, r, best, {}, "ec:1.1.1.1", sure=True)
        assert [[pw.compound(p.ref).name for p in ps] for ps in (r.inputs, r.outputs)] == want
