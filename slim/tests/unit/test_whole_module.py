"""Job 72: a second module of the pathway's name is read only when the organism has it whole."""
from t2pw_slim.lookup.kegg_cpd import whole

ROUTE = [(["R1"], [], []), (["R2", "R3"], [], []), (["R4"], [], [])]  # R4: spontaneous, no ortholog listed


def test_every_step_with_orthologs_needs_a_gene():
    assert whole(ROUTE, {"R1": True, "R2": False, "R3": True})
    assert not whole(ROUTE, {"R1": True, "R2": False, "R3": False})
    assert not whole(ROUTE, {"R1": False, "R2": True})


def test_a_module_with_no_ortholog_listed_is_not_known_to_be_whole():
    assert not whole(ROUTE, {})
