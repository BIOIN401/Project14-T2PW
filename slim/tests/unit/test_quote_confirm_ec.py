"""Job 429: the one reaction of a step's EC number that has a gene of the organism (pure part of quote_confirm.ec_reaction)."""
from t2pw_slim.lookup.quote_confirm import single_hit


def test_one_reaction_with_a_gene_is_taken_with_its_ko_and_genes():
    assert single_hit({"R1": ["K1"], "R2": ["K2"]}, {"K1": ["g1", "g2"]}) == ("R1", "K1", ["g1", "g2"])


def test_two_reactions_with_genes_are_an_ambiguity_and_none_is_taken():
    assert single_hit({"R1": ["K1"], "R2": ["K2"]}, {"K1": ["g1"], "K2": ["g2"]}) == ("", "", [])


def test_no_gene_or_no_ko_gives_nothing():
    assert single_hit({"R1": ["K1"], "R2": []}, {}) == ("", "", [])
    assert single_hit({}, {"K1": ["g1"]}) == ("", "", [])


def test_two_kos_of_one_reaction_are_still_one_reaction():
    assert single_hit({"R1": ["K1", "K2"]}, {"K2": ["g2"]})[0] == "R1"
