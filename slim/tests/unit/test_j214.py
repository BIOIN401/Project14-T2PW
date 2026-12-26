"""Job 214: an enzyme known only by its EC number gets the accepted name."""
from t2pw_slim.lookup.enzyme_names import read_entry, wanted
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction
from t2pw_slim.out.describe_terms import _Text


def test_entry_text():
    assert read_entry("ID   2.8.1.7\nDE   cysteine desulfurase.\nAN   x.\n//\n") == ("cysteine desulfurase", "")
    assert read_entry("DE   two-\nDE   part long\nDE   name.\n") == ("two-part long name", "")
    assert read_entry("DE   Transferred entry: 1.3.8.1.\n") == ("", "1.3.8.1")
    assert read_entry("DE   Transferred entry: 1.1.1.303 and 1.1.1.304.\n") == ("", "")
    assert read_entry("DE   Deleted entry.\n") == ("", "")
    assert read_entry("<!DOCTYPE html>\n<html>") == ("", "")


def test_who_is_renamed():
    kegg, paper = [Evidence(kind="db", db="KEGG")], [Evidence(kind="paper", paper="PMID:1")]
    assert wanted(Protein("p1", "EC 2.8.1.7", ec=["2.8.1.7"], evidence=paper)) == ("2.8.1.7", True)
    assert wanted(Protein("p1", "EC 1.1.1.-", ec=["1.1.1.-"], evidence=kegg)) == ("", False)
    title = "retinal:NAD+ oxidoreductase"
    assert wanted(Protein("p1", title, ec=["1.2.1.36"], evidence=kegg)) == ("1.2.1.36", False)
    assert wanted(Protein("p1", title, ec=["1.2.1.36"], evidence=kegg + paper)) == ("", False)
    assert wanted(Protein("p1", "retinal dehydrogenase", ec=["1.2.1.36"], evidence=kegg)) == ("", False)


def test_a_looked_up_name_keeps_its_number_in_the_description():
    pw = Pathway("x", "y", compounds=[Compound("c1", "a"), Compound("c2", "b")],
                 proteins=[Protein("p1", "cysteine desulfurase", ec=["2.8.1.7"],
                                   evidence=[Evidence(kind="db", db="ENZYME", accession="2.8.1.7")])],
                 reactions=[Reaction("r1", [Participant("c1")], [Participant("c2")], enzymes=["p1"])])
    assert _Text(pw).tag(pw.reactions[0]) == "(cysteine desulfurase, EC 2.8.1.7, R1)"
