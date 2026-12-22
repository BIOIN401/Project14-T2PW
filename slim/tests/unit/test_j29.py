"""Job 29: the database backbone. Pure-function checks only (no fake replies); the AraCyc lines are real, read 2026-12-19."""

HEAD = "Compound_id\tCompound_common_name\tCompound_synonyms\tMW\tFormula\tSmiles\tLinks\tEC\tReaction_equation\tPathway\n"


CAROTENOID = "C19811\t9-cis-Epoxycarotenoid\nC21915\tCarotenoid beta-end group\nC21916\tCarotenoid phi-end group\n"  # real find/compound/carotenoid
HEME = "C00032\tHeme; Haem; Protoheme; Heme B; Protoheme IX\nC00748\tSiroheme\n"  # real find/compound/heme


def test_a_target_is_a_class_when_kegg_finds_compounds_but_none_named_like_it():
    from t2pw_slim.lookup.kegg import _t
    from t2pw_slim.lookup.kegg_parse import is_class
    assert is_class(CAROTENOID, ["carotenoid"], _t)
    assert not is_class(HEME, ["heme"], _t)  # Heme is a compound: no class, whatever the map holds
    assert not is_class("", ["histidine"], _t)  # no hit says nothing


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


def test_control_characters_become_replacement_character():
    from t2pw_slim.model import clean
    from t2pw_slim.inputs.pdf import _join
    assert clean("cystathionine \x1c-lyase\n", "\ufffd") == "cystathionine \ufffd-lyase\n"
    assert clean("a\x00b") == "ab"
    assert "\x1c" not in _join([clean("x \x1c y", "\ufffd")])
