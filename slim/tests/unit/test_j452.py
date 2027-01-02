from t2pw_slim.lookup.rhea_comp import pair_only
from t2pw_slim.model import Evidence, Reaction


def _r(*ev, rhea="RHEA:1"):
    return Reaction(id="r1", inputs=[], outputs=[], evidence=list(ev), rhea=rhea)


def test_pair_only_is_true_only_for_a_record_found_by_the_pair():
    paper = Evidence(kind="paper", note="q")
    assert pair_only(_r(paper, Evidence(kind="db", db="Rhea", accession="RHEA:1", note="chebi:1 chebi:2")))
    assert not pair_only(_r(paper, Evidence(kind="db", db="Rhea", accession="RHEA:1", note="ec:1.1.1.1")))
    assert not pair_only(_r(paper, Evidence(kind="db", db="Rhea", accession="RHEA:1", note="chebi:1 chebi:2"), Evidence(kind="db", db="KEGG", accession="R00001")))
    assert not pair_only(_r(paper, rhea=None))
