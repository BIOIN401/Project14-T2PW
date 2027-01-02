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


def test_twin_same_molecules_by_id_and_never_a_different_real_step():
    from t2pw_slim.model import Compound, Participant, Pathway, Reaction
    pw = Pathway(name="x", organism="x")
    names = [("A", "CHEBI:1"), ("A again", "CHEBI:1"), ("B", "CHEBI:2"), ("B again", "CHEBI:2"), ("C", "CHEBI:3"),
             ("[red]", "CHEBI:9"), ("[ox]", "CHEBI:8"), ("maltose", "CHEBI:10"), ("sucrose", "CHEBI:11"), ("glucose", "CHEBI:12"),
             ("fructose", "CHEBI:13"), ("serine", "CHEBI:14"), ("glycine", "CHEBI:15"), ("glyoxylate", "CHEBI:16"),
             ("hydroxypyruvate", "CHEBI:17"), ("cytochrome", "CHEBI:18"), ("cytochrome red", "CHEBI:19")]
    for i, (n, chebi) in enumerate(names):
        pw.compounds.append(Compound(id=n, name=n, chebi=chebi, side=False))
    step = lambda i, a, b, place=None: Reaction(id=i, inputs=[Participant(ref=x) for x in a], outputs=[Participant(ref=x) for x in b],  # noqa: E731
                                                 enzymes=[], place=place, reversible=None, status="possible", evidence=[], scope="core")
    old = step("r1", ["A", "[red]"], ["B", "[ox]"], "plastid")  # A + class partner -> B + class partner
    sucrose = step("r2", ["sucrose"], ["glucose", "fructose"])
    transam = step("r3", ["serine", "glyoxylate"], ["hydroxypyruvate", "glycine"], "cytosol")
    cyt = step("r4", ["cytochrome", "A"], ["cytochrome red", "B"])
    pw.reactions += [old, sucrose, transam, cyt]
    ident = lambda c: frozenset({c.chebi})  # noqa: E731
    assert PM.twin(pw, step("n1", ["A again"], ["B again"]), ident) is old  # the same molecules under other names, a class partner left out
    assert PM.twin(pw, step("n2", ["maltose"], ["glucose"]), ident) is None  # maltose to glucose is not sucrose to glucose and fructose
    assert PM.twin(pw, step("n3", ["serine"], ["glycine"]), ident) is None  # a real molecule left over on each side is another step
    assert PM.twin(pw, step("n4", ["A"], ["B"], "cytosol"), ident) is None  # another place (plastid against cytosol)
    assert PM.twin(pw, step("n5", ["B"], ["A"], "plastid"), ident) is None  # the other direction
    assert PM.twin(pw, step("n6", ["A"], ["C"]), ident) is None
    assert PM.twin(pw, step("n7", ["A"], []), ident) is None  # an empty side is not the old step's side with a class partner


def test_settle_frame_step_joins_in_one_place_and_dashes_what_it_cannot_show_new():
    from t2pw_slim.model import Compound, Participant, Pathway, Reaction
    pw = Pathway(name="x", organism="x")
    for n, chebi in (("A", "CHEBI:1"), ("B", "CHEBI:2"), ("maltose", "CHEBI:3"), ("sucrose", "CHEBI:4"), ("glucose", "CHEBI:5"),
                     ("fructose", "CHEBI:6"), ("glycerate", "CHEBI:7"), ("hydroxypyruvate", "CHEBI:8"), ("mystery", None)):
        pw.compounds.append(Compound(id=n, name=n, chebi=chebi, side=False))
    step = lambda i, a, b, place=None, ec=(): Reaction(id=i, inputs=[Participant(ref=x) for x in a], outputs=[Participant(ref=x) for x in b],  # noqa: E731
                                                       enzymes=[], place=place, reversible=None, status="possible", evidence=[], scope="core", ec=list(ec))
    ident = lambda c: frozenset({c.chebi or c.name})  # noqa: E731
    run = lambda new: (pw.reactions.append(new), PM.settle(pw, new, ident, "t"))[1]  # noqa: E731
    pw.reactions.append(step("r1", ["A"], ["B"], "plastid"))
    assert run(step("n1", ["A"], ["B"], "chloroplast_stroma")) == "joined" and len(pw.reactions) == 1  # one place holds the other
    assert run(step("n2", ["A"], ["B"])) == "joined" and len(pw.reactions) == 1  # a missing place
    pw.reactions.append(step("r2", ["glycerate"], ["hydroxypyruvate"], "cytosol"))
    new = step("n3", ["glycerate"], ["hydroxypyruvate"], "peroxisome")
    assert run(new) == "dashed" and new in pw.reactions and len(pw.reactions) == 3  # another compartment is another step, not solid
    pw.reactions.append(step("r3", ["A"], ["B"], "peroxisome"))
    new = step("n4", ["A"], ["B"], "cytosol")
    assert run(new) == "dashed" and new in pw.reactions  # two copies, none in its place: added, dashed
    pw.reactions.append(step("r4", ["sucrose"], ["glucose", "fructose"], None, ["3.2.1.26"]))
    assert run(step("n5", ["maltose"], ["glucose"], None, ["3.2.1.26"])) == "new"  # the same EC and glucose: another step, keeps its status
    assert run(step("n7", ["mystery"], ["fructose"])) == "new"  # a molecule with no id is no reason to dash
    for i, (a, b) in enumerate((("C1", "C2"), ("C2", "C3"), ("C3", "C4"))):  # three rounds of a cycle with the same EC
        for c in (a, b):
            if pw.compound(c) is None:
                pw.compounds.append(Compound(id=c, name=c, chebi=None, side=False))
        assert run(step(f"b{i}", [a], [b], None, ["2.3.1.16"])) == "new"
