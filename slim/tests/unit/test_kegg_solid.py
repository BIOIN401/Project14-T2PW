"""Job 55: the one function that makes a database step solid, and the copy test every rule shares (pure, literal inputs)."""
from t2pw_slim.lookup.kegg_solid import copy_of, make_solid, own_map
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def pw() -> Pathway:
    ev = [Evidence(kind="db", db="KEGG", accession="R00001", note="KEGG map map00001 (x), reaction R00001"), Evidence(kind="db", db="KEGG", accession="R00002", note="other")]
    return Pathway(name="x", organism="o", compounds=[Compound(id="c1", name="a", kegg="C00001"), Compound(id="c2", name="b", kegg="C00002")],
                   reactions=[Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="possible", reversible=True, evidence=ev),
                              Reaction(id="r2", inputs=[Participant("c2")], outputs=[Participant("c1")], status="filled")])


def test_make_solid_writes_status_direction_weak_bookkeeping_and_the_note_on_one_evidence():
    p, weak = pw(), set()
    assert make_solid(p, p.reactions[0], weak, "why", "R00001", "; because")
    r = p.reactions[0]
    assert (r.status, r.reversible) == ("filled", None)
    assert weak == {"r1"} and p.run["weak_direction"] == ["r1"]
    assert [e.note for e in r.evidence] == ["KEGG map map00001 (x), reaction R00001; because", "other"]


def test_copy_of_sees_the_same_step_and_the_step_run_the_other_way():
    p = pw()
    assert copy_of(p, {"c1"}, {"c2"}, [p.reactions[1]])  # r2 runs c2 -> c1: the reverse of c1 -> c2
    assert copy_of(p, {"c1"}, {"c2"}, [p.reactions[0]])
    assert not copy_of(p, {"c1"}, {"c3"}, [p.reactions[0]])


def test_one_rule_a_step_goes_solid_only_from_the_pathways_own_map():
    p = pw()
    assert own_map(p, "X") and not own_map(p, "Cysteine and methionine metabolism")
    p.name = "Purine metabolism"  # a bigger map that holds the pathway is not the pathway
    weak: set = set()
    assert not make_solid(p, p.reactions[0], weak, "why", "R00001", "; because")
    assert (p.reactions[0].status, p.reactions[0].reversible, weak) == ("possible", True, set())
    p.reactions[0].evidence[0].note = "KEGG map map00230 (Purine metabolism), reaction R00001"
    assert make_solid(p, p.reactions[0], weak, "why") and p.reactions[0].status == "filled"


def test_own_map_matches_one_pathway_by_its_main_words_and_never_a_neighbour():
    p = pw()
    for name, title in [("Folate metabolism", "One carbon pool by folate"), ("Bile acid biosynthesis", "Primary bile acid biosynthesis")]:
        p.name = name
        assert own_map(p, title), name
    for name, title in [("Cysteine metabolism", "Cysteine and methionine metabolism"), ("Glycolysis", "Glycolysis / Gluconeogenesis"),
                        ("Tryptophan biosynthesis", "Phenylalanine, tyrosine and tryptophan biosynthesis"),
                        ("Tryptophan biosynthesis", "Tryptophan metabolism"), ("D-galactose degradation", "Galactose metabolism"),
                        ("Lysine degradation", "Lysine biosynthesis"), ("Indole biosynthesis", "Indole diterpene alkaloid biosynthesis"),
                        ("Metabolism", "Purine metabolism"),
                        ("Shikimate pathway", "Biosynthesis of alkaloids derived from shikimate pathway")]:
        p.name = name
        assert not own_map(p, title), (name, title)


def test_the_frame_takes_the_exact_title_then_the_own_map_then_the_first_that_holds_the_target():
    from t2pw_slim.lookup.kegg import pick_map
    maps = [["map00670", "One carbon pool by folate"], ["map00790", "Folate biosynthesis"], ["map09999", "Antifolate resistance of folate"]]
    p = pw()
    p.name = "Folate biosynthesis"
    assert pick_map(p, maps, "folate")[0][0] == "map00790"
    p.name = "Folate metabolism"
    assert pick_map(p, maps, "folate")[0][0] == "map00670"
    p.name = "Folate degradation"  # no map is its own: the first whose title holds the target, as before
    assert pick_map(p, maps[1:], "folate")[0][0] == "map00790" and pick_map(p, maps, "biotin") == []


def test_a_map_with_no_reactions_is_never_the_pick():
    from t2pw_slim.lookup.kegg import read_map
    maps = [["map04913", "Ovarian steroidogenesis"], ["map00140", "Steroidogenesis"]]
    links = {"map00140": "path:map00140\trn:R00001\npath:map00140\trn:R00001"}
    assert read_map(maps, lambda m: links.get(m, "")) == (maps[1], ["R00001"])
    assert read_map(maps[:1], lambda m: "") == (None, [])


def test_a_title_with_every_main_word_in_any_order_is_taken_and_one_word_is_not():
    from t2pw_slim.lookup.kegg import word_maps
    from t2pw_slim.lookup.kegg_solid import same_kind
    maps = [["map00260", "Glycine, serine and threonine metabolism"], ["map00630", "Glyoxylate metabolism"], ["map09999", "Serine and glycine degradation"]]
    assert [m[0] for m in word_maps("Serine and glycine degradation pathway", maps, "serine and glycine")] == ["map09999", "map00260"]
    assert word_maps("Glycine metabolism", maps, "glycine") == []
    p = pw()
    p.name, p.run["kegg_own"] = "Glycine and serine metabolism", ["Glycine, serine and threonine metabolism"]
    assert own_map(p, "Glycine, serine and threonine metabolism") and not own_map(p, "Glyoxylate metabolism")
    assert same_kind("Glycine and serine metabolism", maps[0][1]) and not same_kind("Phenylalanine and tyrosine metabolism", "Phenylalanine, tyrosine and tryptophan biosynthesis")


def test_a_one_letter_kegg_name_is_dropped_unless_it_is_the_only_one():
    from t2pw_slim.lookup.kegg_parse import parse_flat
    text = "ENTRY       C00028\nNAME        Acceptor;\n            Hydrogen-acceptor;\n            A;\n            Oxidized donor\n///\nENTRY       C99999\nNAME        Z\n///\n"
    assert [e["NAME"] for e in parse_flat(text)] == [["Acceptor;", "Hydrogen-acceptor;", "Oxidized donor"], ["Z"]]



def test_the_other_names_of_a_compound_named_exactly_as_the_target_and_own_under_one_of_them():
    from t2pw_slim.lookup.kegg import other_names, own_alias
    text = "cpd:C00158\tCitrate; Citric acid; 2-Hydroxy-1,2,3-propanetricarboxylate\ncpd:C99999\tCitric acid ester; Ester\n"
    names = other_names(text, "Citric acid cycle", "citric acid")
    assert names[0] == ("citrate cycle", "citrate") and "ester" not in [n for _, n in names]
    assert own_alias(names, "Citrate cycle (TCA cycle)") and not own_alias(names, "Glyoxylate and dicarboxylate metabolism")
    assert other_names(text, "Citric cycle", "citric") == []
