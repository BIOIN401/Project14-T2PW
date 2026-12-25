"""Job 168: a database record held because the organism has no gene for it confirms no step."""
from t2pw_slim.build.scope import dash_unconfirmed
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

FRAME = "KEGG module M00565 (x), reaction R01824, EC 5.4.99.15; ath has no gene for it, so it is only possible"
LOOP = "KEGG reaction R00732, found by the search loop, held: R00732: hsa has no gene for EC 1.3.1.43 1.3.1.79: R00732 | x"
PART = "KEGG R1 (EC 1.1.1.1) is one of 2 reactions; ath genes: ath:AT1; but another part of the chain has no gene, so it is only possible"
REACTOME = "Reactome reaction R-HSA-1: a; none of the enzymes it names (X) has a gene of the organism, so it is only possible"
PARTIAL = "KEGG module M00032 (x), reaction R01933, EC 1.2.1.-; hsa has no gene for it, so it is only possible"


def test_only_a_record_that_says_there_is_no_gene_stops_confirming():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound("a", "a"), Compound("b", "b")]

    def step(rid, *notes, **kw):
        evs = [Evidence(kind="paper")] + [Evidence(kind="db", db="KEGG", note=n) for n in notes]
        return Reaction(rid, [Participant("a")], [Participant("b")], evidence=evs, **kw)
    pw.reactions = [step("frame", FRAME), step("loop", LOOP, LOOP), step("other", FRAME, "KEGG reaction R2"),
                    step("rhea", FRAME, rhea="RHEA:1"), step("part", PART), step("partial", PARTIAL), step("named", REACTOME)]
    assert dash_unconfirmed(pw) == ["frame", "loop", "named"]
    assert [n.text for n in pw.notes if n.about == "frame"] == [
        "Every database record on this step says the organism has no gene for it, so it is possible and left out of the SBML."]
