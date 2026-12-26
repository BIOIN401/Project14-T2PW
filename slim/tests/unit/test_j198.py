"""Job 198 (ERRORS.md A190): a UniProt line's step has a blank scope and reads as core; a neighbour step it joins stays a neighbour."""
from t2pw_slim.build.rejoin import merge_steps
from t2pw_slim.llm.second_look import gaps
from t2pw_slim.model import Compound, Participant, Pathway, Reaction
from t2pw_slim.out.describe_terms import _solid


def step(i: str, a: str, b: str, scope: str) -> Reaction:
    return Reaction(id=i, inputs=[Participant(a)], outputs=[Participant(b)], status="filled", scope=scope)


def test_blank_scope_reads_as_core():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound(id=c, name=c) for c in ("c1", "c2", "c3")]
    pw.reactions = [step("r1", "c1", "c2", "core"), step("r2", "c2", "c3", "")]
    assert gaps(pw, all_ends=True) == (["c1"], ["c3"])  # the blank step's product is the loose end, c2 is not one
    assert _solid(pw.reactions[1])


def test_a_blank_copy_does_not_raise_a_neighbour():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound(id=c, name=c) for c in ("c1", "c2")]
    pw.reactions = [step("r1", "c1", "c2", "neighbour"), step("r2", "c1", "c2", "")]
    merge_steps(pw)
    assert [r.scope for r in pw.reactions] == ["neighbour"]
