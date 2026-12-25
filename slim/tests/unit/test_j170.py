from t2pw_slim.model import Paper, Pathway
from t2pw_slim.run import needs_between


def test_an_abstract_only_paper_does_not_skip_the_kegg_step_check():
    pw = Pathway(name="x", organism="Arabidopsis thaliana",
                 papers=[Paper(id="PMID:1", title="t", text_source="abstract_only", chars=1, found_by="user")])
    assert needs_between(pw)  # no whole frame was used
    pw.run["kegg"] = {"id": "M00000", "added": 0}
    assert not needs_between(pw)
