"""Job 178: why a step got no place, on literal answers."""
from t2pw_slim.lookup.db_place import why_none


def test_why_none():
    assert "names no enzyme" in why_none(9606, [], [], False)
    assert "accession or a complete EC" in why_none(9606, [], [], True)
    assert "taxon id" in why_none(None, ["1.1.1.1"], [], True)
    assert "too many" in why_none(9606, ["1.1.1.1"], [None], True)
    assert why_none(9606, ["1.1.1.1", "2.2.2.2"], [{}, {}], True).startswith("UniProt has no reviewed entry of EC 1.1.1.1, 2.2.2.2")
    assert why_none(9606, ["1.1.1.1"], [{"P1": ["Cytoplasm"], "P2": []}], True) \
        == "UniProt states no location for 1 of 2 reviewed entries of EC 1.1.1.1 (P2)"
    assert why_none(9606, ["1.1.1.1"], [{"P1": ["Cytoplasm"], "P2": [], "P3": ["Mitochondrion"]}], True) \
        .endswith("do not give one known compartment: Cytoplasm, Mitochondrion")
