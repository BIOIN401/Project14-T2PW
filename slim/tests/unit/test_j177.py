"""Job 177: a KEGG join goes solid when both compounds are on solid steps and KEGG's arrow agrees. Literal pathways and arrows."""
from t2pw_slim.build.scope import raise_joins
from t2pw_slim.lookup.kegg_link import JOIN
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

AGREES = {"R00001": [("irreversible", {"C00002"}, {"C00003"})]}  # b -> c
NAMES = {"c1": "alanine", "c2": "b", "c3": "c", "c4": "d"}


def step(i, ins, outs, status="filled", ev=None):
    return Reaction(id=i, inputs=[Participant(c) for c in ins.split()], outputs=[Participant(c) for c in outs.split()], status=status,
                    evidence=list(ev or [Evidence(kind="paper", paper="TEXT:1", quote="q")]))


def join(ins="c2", outs="c3"):
    return step("j", ins, outs, "possible", [Evidence(kind="db", db="KEGG", accession="R00001", note="KEGG R00001" + JOIN)])


def path(*reactions):
    pw = Pathway(name="alanine metabolism", organism="Homo sapiens", reactions=list(reactions),
                 compounds=[Compound(id=i, name=n, kegg="C0000" + i[1:]) for i, n in NAMES.items()])
    pw.run["kegg_connect"] = {"added": [{"reaction": "R00001", "step": "j", "from": "b", "to": "c"}]}
    return pw


ENDS = (step("r1", "c1", "c2"), step("r2", "c3", "c4"))  # b and c are on solid steps


def test_both_ends_and_an_agreeing_arrow_make_a_join_solid():
    pw = path(*ENDS, join())
    assert raise_joins(pw, AGREES, {}) == ["j"]
    r = pw.reactions[-1]
    assert r.status == "filled" and "only possible" not in r.evidence[0].note
    assert raise_joins(pw, AGREES, {}) == []


def test_a_join_stays_dashed():
    assert raise_joins(path(ENDS[0], join()), AGREES, {}) == []  # one end only
    assert raise_joins(path(*ENDS, join()), {}, {}) == []  # no arrow
    assert raise_joins(path(*ENDS, join()), {"R00001": [("irreversible", {"C00003"}, {"C00002"})]}, {}) == []  # against it
    assert raise_joins(path(*ENDS, step("r3", "c3", "c2"), join()), AGREES, {}) == []  # a solid step already, either way
    assert raise_joins(path(*ENDS, join("c2 c4", "c3 c4")), AGREES, {}) == []  # d on both sides
    other = {"R00001": [("irreversible", {"C00002"}, {"C00001"})]}
    assert raise_joins(path(*ENDS, join("c2", "c3 c1")), other, {}) == []  # the arrow makes another product, not c


def test_a_module_line_is_the_arrow_when_the_maps_draw_none():
    assert raise_joins(path(*ENDS, join()), {}, {"00999": [(["R00001"], ["C00002"], ["C00003"])]}) == ["j"]
