"""Job 99: a KEGG module whose title sits inside the pathway name."""
from t2pw_slim.lookup.kegg_cpd import title_in


def test_title_inside_the_name():
    assert title_in("Mitochondrial Beta-Oxidation of Short Chain Fatty Acids", "beta-Oxidation")
    assert title_in("Cytoplasmic fatty acid biosynthesis, elongation", "Fatty acid biosynthesis, elongation => palmitate")


def test_one_word_a_missing_word_or_the_other_way_is_not_enough():
    assert not title_in("Urea cycle and arginine", "Urea cycle")  # one main word once "cycle" is aside
    assert not title_in("Oxidation of Branched-Chain Fatty Acids", "beta-Oxidation")
    assert not title_in("Fatty acid degradation by elongation", "Fatty acid biosynthesis, elongation")
    assert not title_in("Beta alanine", "Alanine degradation => beta-pyruvate, gamma step")
