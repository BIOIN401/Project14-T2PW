"""Job 440: a database pathway that holds the run's pathway under another name (lookup/pathway_match.py). Literal inputs only."""

from t2pw_slim.lookup import pathway_match as PM
from t2pw_slim.lookup import plantcyc
from t2pw_slim.lookup.reactome import HUMAN_MAKE, MAKE, _walk


def test_named_like_says_the_words_and_a_source_only():
    assert PM.named_like("Ethylene biosynthesis from methionine", "Ethylene biosynthesis")
    assert PM.named_like("Glycogen synthesis", "Glycogen biosynthesis")
    assert PM.named_like("plastoquinol-9 biosynthesis I", "Plastoquinone biosynthesis")  # the reduced form is the same stem
    assert PM.named_like("vitamin E biosynthesis (tocopherols)", "Tocopherol biosynthesis")  # the gloss holds the target
    assert not PM.named_like("Ethylene biosynthesis and signaling", "Ethylene biosynthesis")
    assert not PM.named_like("Regulation of cholesterol biosynthesis by SREBP", "Cholesterol biosynthesis")
    assert not PM.named_like("Glutathione conjugation", "Glutathione biosynthesis")
    assert not PM.named_like("Cholesterol degradation", "Cholesterol biosynthesis")
    assert not PM.named_like("Glycogen metabolism", "Glycogen biosynthesis")  # no making verb
    assert not PM.named_like("Sterol biosynthesis", "Phytosterol biosynthesis")  # a shorter word is another molecule


def test_gloss_from_or_via_is_a_source_not_the_target():
    assert not PM.named_like("L-proline biosynthesis I (from L-glutamate)", "Glutamate biosynthesis")
    assert not PM.named_like("arginine biosynthesis II (via L-ornithine)", "Ornithine biosynthesis")
    assert not PM.named_like("GDP-L-fucose biosynthesis I (from GDP-D-mannose)", "GDP-mannose biosynthesis")


def test_content_route_needs_a_making_word_in_the_run_name():
    from t2pw_slim.lookup.reactome import find_other
    tree = [{"stId": "R-1", "name": "Aspartate and asparagine metabolism", "type": "Pathway"}]
    assert find_other(None, "", tree, "beta-Alanine Metabolism", 9606, "Reactome") is None  # no fetcher is needed: no route runs
    assert find_other(None, "", tree, "Butyrate Metabolism", 9606, "Reactome") is None


def test_find_like_takes_one_or_none():
    a = {"stId": "R-1", "name": "Ethylene biosynthesis from methionine", "type": "Pathway"}
    b = {"stId": "R-2", "name": "Ethylene biosynthesis from ACC", "type": "Pathway"}
    assert PM.find_like([a], "Ethylene biosynthesis", _walk) == a
    assert PM.find_like([a, b], "Ethylene biosynthesis", _walk) is None


def test_by_content_leaf_that_makes_the_target_and_tie_break_by_name():
    leaf = lambda i, n: {"stId": i, "name": n, "type": "Pathway"}  # noqa: E731
    cortisol = leaf("R-3", "Glucocorticoid biosynthesis")
    proteins = {"stId": "R-4", "name": "Metabolism of proteins", "type": "Pathway", "children": [leaf("R-5", "Phosphorylation")]}
    tree = [{"stId": "R-0", "name": "Metabolism", "type": "TopLevelPathway", "children": [cortisol, proteins]}]
    holds = lambda n: n["stId"] in {"R-0", "R-3", "R-4", "R-5"}  # noqa: E731
    assert PM.by_content(tree, holds, HUMAN_MAKE, "Cortisol biosynthesis") == cortisol  # a pathway that only has it below is not one
    bh4, other = leaf("R-6", "Tetrahydrobiopterin (BH4) synthesis, recycling"), leaf("R-7", "Catecholamine biosynthesis")
    tree = [{"stId": "R-0", "name": "Metabolism", "type": "TopLevelPathway", "children": [bh4, other]}]
    assert PM.by_content(tree, lambda n: True, MAKE, "Tetrahydrobiopterin biosynthesis") == bh4
    assert PM.by_content(tree, lambda n: True, MAKE, "Serotonin biosynthesis") is None  # two fit and neither says it: none


def test_aracyc_parse_exact_name_first_then_named_like():
    row = lambda p, eq: "\t".join(["C1", "", "", "", "", "", "", "EC-2.1.1.95", eq, p])  # noqa: E731
    text = "Compound_id\t\n" + "\n".join([row("vitamin E biosynthesis (tocopherols)", "a -> b"), row("abscisic acid biosynthesis", "c -> d"),
                                         row("phylloquinol biosynthesis", "e -> f"), row("phylloquinone biosynthesis I", "g -> h")])
    assert list(plantcyc.parse(text, "Tocopherol biosynthesis")) == ["vitamin E biosynthesis (tocopherols)"]
    assert list(plantcyc.parse(text, "Phylloquinone biosynthesis")) == ["phylloquinone biosynthesis I"]  # the exact name wins
    assert plantcyc.parse(text, "Jasmonic acid biosynthesis") == {}


def test_twin_same_main_molecules_by_id_with_a_redox_partner():
    from t2pw_slim.model import Compound, Participant, Pathway, Reaction
    pw = Pathway(name="x", organism="x")
    for i, (n, chebi, side) in enumerate([("A", "CHEBI:1", False), ("A again", "CHEBI:1", False), ("B", "CHEBI:2", False),
                                          ("B again", "CHEBI:2", False), ("C", "CHEBI:3", False), ("red", "CHEBI:9", False), ("ox", "CHEBI:8", False)]):
        pw.compounds.append(Compound(id=f"c{i}", name=n, chebi=chebi, side=side))
    step = lambda i, a, b, place: Reaction(id=i, inputs=[Participant(ref=x) for x in a], outputs=[Participant(ref=x) for x in b],  # noqa: E731
                                            enzymes=[], place=place, reversible=None, status="possible", evidence=[], scope="core")
    old = step("r1", ["c0", "c5"], ["c2", "c6"], "plastid")  # A + reduced partner -> B + oxidised partner
    pw.reactions += [old, step("r2", ["c0"], ["c4"], "plastid")]
    ident = lambda c: frozenset({c.chebi})  # noqa: E731
    assert PM.twin(pw, step("r3", ["c1"], ["c3"], None), ident) is old  # the same molecules under other names, no place given
    assert PM.twin(pw, step("r4", ["c1"], ["c3"], "cytosol"), ident) is old  # another place: still the same step
    assert PM.twin(pw, step("r5", ["c3"], ["c1"], "plastid"), ident) is None  # the other direction
