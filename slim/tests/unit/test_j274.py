"""Job 274: the text leads with the enzyme entry the chain picture leads with; the route question keeps its words."""
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction
from t2pw_slim.out.describe_terms import _Text
from t2pw_slim.out.overview import _enzyme


def test_text_and_picture_lead_with_one_entry():
    pw = Pathway("x", "y", compounds=[Compound("c1", "a"), Compound("c2", "b")],
                 proteins=[Protein("p1", "EC 2.3.1.-"), Protein("p2", "urate oxidase; uricase", gene="UOX"),
                           Protein("p3", "allantoin synthase", gene="TTL")],
                 reactions=[Reaction("r1", [Participant("c1")], [Participant("c2")], enzymes=["p1", "p2", "p3"]),
                            Reaction("r2", [Participant("c1")], [Participant("c2")], ec=["1.1.1.1"])])
    t = _Text(pw)
    assert t.tag(pw.reactions[0]) == "(urate oxidase, UOX, R1)"
    assert _enzyme(t, pw.reactions[0])[0][0][0] == "urate oxidase"
    assert t.asked(pw.reactions[0]) == "(UOX, R1)"  # the first of the shortest
    assert t.tag(pw.reactions[1]) == t.asked(pw.reactions[1]) == "(EC 1.1.1.1, R2)"


def test_a_gene_does_not_change_the_count_of_a_looked_up_name():
    pw = Pathway("x", "y", proteins=[Protein("p1", "cysteine desulfurase", gene="NFS1",
                                             evidence=[Evidence(kind="db", db="ENZYME", accession="2.8.1.7")])])
    assert _Text(pw).uncounted("(cysteine desulfurase, NFS1, EC 2.8.1.7, R1)") == "(NFS1, EC 2.8.1.7, R1)"
