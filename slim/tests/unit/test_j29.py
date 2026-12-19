"""Job 29: the database backbone. Pure-function checks only (no fake replies); the AraCyc lines are real, read 2026-12-19."""
from t2pw_slim.lookup.kegg_map import grow

HEAD = "Compound_id\tCompound_common_name\tCompound_synonyms\tMW\tFormula\tSmiles\tLinks\tEC\tReaction_equation\tPathway\n"


def test_grow_turns_a_reaction_to_follow_the_solid_step_it_is_chained_to():
    # solid: A -> B. R2 is written C <=> B (B is made by a solid step, so B is upstream of nothing: R2 must read B -> C)
    # R3 is written C <=> D and touches nothing solid yet: it joins in the next hop, as written
    eqs = {"R2": ([("C", 1)], [("B", 1)]), "R3": ([("C", 1)], [("D", 1)]), "R9": ([("X", 1)], [("Y", 1)])}
    out = grow(eqs, made={"B"}, eaten={"A"}, skip=set(), allowed=set(eqs))
    assert out == {"R2": True, "R3": False}  # R2 turned round; R9 touches no solid compound and stays possible


def test_grow_keeps_kegg_direction_when_the_shared_compound_is_both_made_and_used():
    eqs = {"R5": ([("B", 1)], [("E", 1)])}
    assert grow(eqs, made={"B"}, eaten={"B"}, skip=set(), allowed={"R5"}) == {"R5": False}


def test_grow_never_chains_through_currency_or_a_hub():
    eqs = {"R7": ([("ATP", 1), ("P", 1)], [("ADP", 1), ("Q", 1)])}
    assert grow(eqs, made={"ATP"}, eaten=set(), skip={"ATP", "ADP"}, allowed={"R7"}) == {}


def test_grow_stops_after_depth_hops():
    from t2pw_slim.lookup import kegg_map
    eqs = {f"R{i}": ([(f"M{i}", 1)], [(f"M{i + 1}", 1)]) for i in range(1, 8)}  # a chain M1 -> M2 -> ... -> M8 hanging off M1
    out = grow(eqs, made={"M1"}, eaten=set(), skip=set(), allowed=set(eqs))
    assert set(out) == {f"R{i}" for i in range(1, kegg_map.DEPTH + 1)}


def test_reverse_of_finds_the_paper_step_that_runs_the_other_way():
    from t2pw_slim.lookup.kegg_look import reverse_of
    from t2pw_slim.model import Participant, Pathway, Reaction
    pw = Pathway(name="x", organism="Homo sapiens")
    pw.reactions.append(Reaction(id="r1", inputs=[Participant(ref="c2")], outputs=[Participant(ref="c1")], status="stated"))
    assert reverse_of(pw, {"c1"}, {"c2"}).id == "r1"  # KEGG says c1 -> c2, the paper c2 -> c1
    assert reverse_of(pw, {"c2"}, {"c1"}) is None
    pw.reactions[0].status = "possible"
    assert reverse_of(pw, {"c1"}, {"c2"}) is None  # only a stated step contradicts


def test_plantcyc_pathway_key_and_parse_take_the_numbered_variants_of_a_name():
    from t2pw_slim.lookup.plantcyc import parse, pathway_key
    assert pathway_key("D-galactose degradation I (Leloir pathway)") == "d-galactose degradation"
    assert pathway_key("choline biosynthesis II") == pathway_key("Choline biosynthesis") == "choline biosynthesis"
    assert pathway_key("phosphatidylcholine biosynthesis I") != "choline biosynthesis"
    text = HEAD + (
        "CHOLINE\tcholine\t\t\t\t\t\tEC-3.1.3.75\tphosphocholine + H2O  ->  choline + phosphate\tcholine biosynthesis I\n"
        "PHOSPHO-CHOLINE\tphosphocholine\t\t\t\t\t\tEC-3.1.3.75\tphosphocholine + H2O  ->  choline + phosphate\tcholine biosynthesis I\n"
        "ETHANOLAMINE\tethanolamine\t\t\t\t\t\tEC-2.7.1.82\tethanolamine + ATP  ->  O-phosphoethanolamine + ADP + H+\tcholine biosynthesis I\n"
        "X\tx\t\t\t\t\t\tEC-2.7.1.82\tethanolamine + ATP  ->  O-phosphoethanolamine + ADP + H+\tphosphatidylcholine biosynthesis I\n")
    got = parse(text, "Choline biosynthesis")
    assert list(got) == ["choline biosynthesis I"] and len(got["choline biosynthesis I"]) == 2  # one entry per equation
    ins, outs, acc = got["choline biosynthesis I"][1]
    assert [n for n, _ in ins] == ["ethanolamine", "ATP"] and outs[0][0] == "O-phosphoethanolamine" and acc == "2.7.1.82"


def test_plantcyc_equation_sides_drop_coefficients_articles_and_compartment_tags():
    from t2pw_slim.lookup.plantcyc import _side
    assert _side("2 a plastoquinone + 15-cis-phytoene[chloroplast]") == [("plastoquinone", 2.0), ("15-cis-phytoene", None)]
    assert _side("2-oxoglutarate + H2O") == [("2-oxoglutarate", None), ("H2O", None)]  # a locant is not a coefficient
