"""Jobs 274, 275: the text leads with the enzyme entry the pictures lead with; the route question keeps its words."""
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Place, Protein, Reaction, Regulation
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


def test_an_enzyme_named_by_a_drawn_regulation_leads_as_on_the_map():
    pw = Pathway("x", "y", compounds=[Compound("c1", "a"), Compound("c2", "b")], places=[Place("cyt", "Cytosol", "compartment")],
                 proteins=[Protein("p1", "GCL"), Protein("p2", "GCLC"), Protein("p3", "EC 6.3.2.2")],
                 reactions=[Reaction("r1", [Participant("c1")], [Participant("c2")], enzymes=["p1", "p2", "p3"], place="cyt")],
                 regulations=[Regulation("g1", "c1", "p3", "inhibits")])
    assert _Text(pw).tag(pw.reactions[0]) == "(EC 6.3.2.2, R1)"
    assert _enzyme(_Text(pw), pw.reactions[0])[0][0][0] == "EC 6.3.2.2"
    pw.regulations = [Regulation("g1", "p2", "r9", "inhibits")]  # its target is not drawn, so the map draws no link
    assert _Text(pw).tag(pw.reactions[0]) == "(GCL, R1)"
