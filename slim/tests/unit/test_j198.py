"""Job 198 (ERRORS.md A190): a UniProt line's step has a blank scope and reads as core; a neighbour step it joins stays a neighbour."""
from t2pw_slim.build.rejoin import merge_steps
from t2pw_slim.build.scope import mark
from t2pw_slim.llm.second_look import gaps
from t2pw_slim.lookup.uniprot_path import NOTE
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction
from t2pw_slim.out.describe_terms import _solid


def step(i: str, a: str, b: str, scope: str) -> Reaction:
    return Reaction(id=i, inputs=[Participant(a)], outputs=[Participant(b)], status="filled", scope=scope)


def test_blank_scope_reads_as_core():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound(id=c, name=c) for c in ("c1", "c2", "c3")]
    pw.reactions = [step("r1", "c1", "c2", "core"), step("r2", "c2", "c3", "")]
    assert gaps(pw, all_ends=True) == (["c1"], ["c3"])  # the blank step's product is the loose end, c2 is not one
    assert _solid(pw.reactions[1])


def test_a_blank_copy_and_a_neighbour_stay_a_neighbour_in_either_order():
    for first, second in (("neighbour", ""), ("", "neighbour")):
        pw = Pathway(name="x", organism="y")
        pw.compounds = [Compound(id=c, name=c) for c in ("c1", "c2")]
        pw.reactions = [step("r1", "c1", "c2", first), step("r2", "c1", "c2", second)]
        merge_steps(pw)
        assert [r.scope for r in pw.reactions] == ["neighbour"]


def test_a_uniprot_step_with_a_paper_is_not_dashed_for_its_blank_scope():
    for scope in ("", "core"):
        pw = Pathway(name="zeta biosynthesis", organism="y")
        pw.compounds = [Compound(id=f"c{i}", name=n, kegg=f"C0000{i}") for i, n in enumerate(("alpha1", "beta1", "gamma1", "zeta"), 1)]
        pw.reactions = [step("r1", "c1", "c2", scope), step("r9", "c3", "c4", "core")]
        pw.reactions[0].evidence = [Evidence(kind="db", db="Rhea", accession="RHEA:1", note=NOTE + " of X: a; b; c from d: step 1/1"),
                                    Evidence(kind="paper", paper="PMID:1", quote="q")]
        pw.reactions[1].evidence = [Evidence(kind="db", db="KEGG", accession="R1", note="KEGG module M00001 (x)")]
        assert mark(pw) == []
