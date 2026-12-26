"""Job 181: a Reactome pathway name matches with its bracketed glosses ignored. Literal inputs."""
from t2pw_slim.lookup.reactome import find_pathway


def node(i, name, **kw):
    return {"type": "Pathway", "stId": i, "name": name, **kw}


def test_gloss_is_ignored_and_the_words_must_be_the_same():
    omega = node("R-1", "alpha-linolenic (omega3) and linoleic (omega6) acid metabolism")
    tree = [node("R-0", "Metabolism", children=[omega, node("R-2", "Glutathione conjugation")])]
    assert find_pathway(tree, "Alpha-linolenic acid and linoleic acid metabolism") == omega
    assert find_pathway(tree, "Linoleic acid metabolism") is None
    assert find_pathway(tree, "Glutathione biosynthesis") is None


def test_exact_wins_two_matches_give_none_and_one_pathway_twice_counts_once():
    a, b, c = node("R-1", "Synthesis of PC (liver)"), node("R-2", "Synthesis of PC (gut)"), node("R-3", "Synthesis of PC")
    assert find_pathway([a, b, c], "synthesis of pc") == c
    assert find_pathway([a, b], "Synthesis of PC") is None
    assert find_pathway([a, dict(a)], "Synthesis of PC") == a


def test_a_bracket_that_is_part_of_a_word_is_no_gloss():
    assert find_pathway([node("R-1", "(R)-mevalonate pathway")], "Mevalonate pathway") is None
