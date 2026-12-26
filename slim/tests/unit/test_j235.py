"""Job 235: a row does not end with nothing solid because the steps the link rule hung on were dashed after it."""
from t2pw_slim.build.scope import dash_unconfirmed, mark
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw(paper_step_has_a_record, listed_step_has_a_record=True):
    loop = [Evidence("db", db="Rhea", accession="RHEA:1", note="Rhea reaction RHEA:1, found by the search loop (go list): x")]
    held = [Evidence("db", db="Rhea", accession="RHEA:1", note="found by the search loop (go list); hsa has no gene for EC 1.1.1.1")]
    paper = [Evidence("paper", paper="PMID:1", quote="p gives q")] + [Evidence("db", db="KEGG", accession="R00001")] * paper_step_has_a_record
    pw = Pathway(name="Omega metabolism and sigma transport", organism="Homo sapiens", compounds=[Compound(c, c) for c in "pqxy"])
    pw.reactions = [Reaction("r1", [Participant("p")], [Participant("q")], status="stated", evidence=paper),
                    Reaction("r2", [Participant("x")], [Participant("y")], status="filled", evidence=loop if listed_step_has_a_record else held)]
    pw.run["links"] = {"r2": []}
    assert mark(pw) == ["r2"]
    return pw


def test_the_database_step_comes_back_when_its_anchors_are_dashed():
    pw = _pw(False)
    assert dash_unconfirmed(pw) == ["r1"] and [r.status for r in pw.reactions] == ["possible", "filled"]
    assert not any(n.about == "r2" and n.text.startswith("Scope: ") for n in pw.notes)
    assert dash_unconfirmed(pw) == []


def test_it_stays_dashed_beside_a_confirmed_anchor_or_without_a_record_of_its_own():
    pw = _pw(True)
    assert dash_unconfirmed(pw) == [] and [r.status for r in pw.reactions] == ["stated", "possible"]
    pw = _pw(False, False)
    assert dash_unconfirmed(pw) == ["r1", "r2"] and all(r.status == "possible" for r in pw.reactions)
