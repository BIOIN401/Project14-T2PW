from t2pw_slim.lookup.organism import renamed


def test_a_datasets_answer_is_one_taxon_or_nothing():
    node = {"query": ["a b"], "taxonomy": {"tax_id": 165179}}
    assert renamed({"taxonomy_nodes": [node]}) == ["165179"]
    assert renamed({"taxonomy_nodes": [{"query": ["a b"], "errors": [{"reason": "not a recognized name"}]}]}) == []
    assert renamed({"taxonomy_nodes": [node, node]}) == [] and renamed(None) == []
