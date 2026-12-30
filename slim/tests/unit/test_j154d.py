"""Job 154d: no taxon or a partial EC number means UniProt is not asked (f=None would fail on any call)."""
from t2pw_slim.lookup.kegg_look import reviewed


def test_no_taxon_or_partial_ec_asks_nothing():
    assert reviewed(None, None, ["1.5.1.1"]) == {}
    assert reviewed(None, 9606, ["1.1.1.-", "2.3.1"]) == {}
