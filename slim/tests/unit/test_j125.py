"""Job 125: the molecules of two rival database records are never added into one step. Literals, no network."""
from t2pw_slim.build.merge import Merger
from t2pw_slim.build.rejoin import merge_steps
from t2pw_slim.llm.schema import Enzyme, Part, Step
from t2pw_slim.lookup import rhea
from t2pw_slim.model import Evidence, Pathway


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
        assert len(r.evidence) == 2 and len(r.enzymes) == 2  # sources and enzymes join either way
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


def test_a_rhea_record_adds_only_its_proton_beside_another_records_cofactors():
    for kind, want in (("db", [["a", "ATP"], ["b", "ADP", "H+"]]), ("paper", [["a", "ATP", "GTP"], ["b", "ADP", "GDP", "H+"]])):
        pw = Pathway(name="x", organism="y")
        r = _add(Merger(pw, []), ["a", "ATP"], ["b", "ADP"], "one", kind)
        ins = [{"name": "a"}, {"name": "GTP"}]
        outs = [{"name": "b"}, {"name": "GDP"}, {"name": "H+"}]
        best = {"hit": {"rhea_id": "RHEA:1", "equation": ""}, "orientation": "forward", "in_side": ins, "out_side": outs,
                "matched": {("in", r.inputs[0].ref): 0, ("out", r.outputs[0].ref): 0}}
        rhea.apply(pw, r, best, {}, "ec:1.1.1.1", sure=True)
        assert _sides(pw, r) == want and r.rhea == "RHEA:1"
