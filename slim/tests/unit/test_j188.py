"""Job 188: unreviewed entries of the reviewed hit's own gene are no rivals for it."""
from t2pw_slim.lookup.proteins import pick


def hit(acc, reviewed, gene, name="aconitate hydratase"):
    return {"accession": acc, "reviewed": reviewed, "gene_names": [gene] if gene else [], "protein_name": name}


def test_reviewed_wins_over_unreviewed_of_its_gene():
    top, _ = pick("ACO2", [hit("T1", False, "ACO2"), hit("R1", True, "aco2")])
    assert top["accession"] == "R1"


def test_still_a_tie():
    reviewed = hit("R1", True, "ACO2")
    for rival in (hit("R2", True, "ACO2"), hit("T1", False, "ACO1"), hit("T1", False, None)):
        assert pick("aconitate hydratase", [reviewed, rival])[0] is None
    # a tie between unreviewed entries only is left as it was
    assert pick("ACO2", [hit("T1", False, "ACO2"), hit("T2", False, "ACO2")])[0] is None
