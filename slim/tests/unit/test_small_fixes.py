"""Fix 10: cargo given as objects, protein regulators, a place inferred from the steps on either side, and gap
checks that no longer replace each other."""
from t2pw_slim.build.merge import merge
from t2pw_slim.build.place_infer import infer
from t2pw_slim.build.summary import mark
from t2pw_slim.checks import evidence, gaps
from t2pw_slim.llm.schema import parse_extraction, step_from
from t2pw_slim.model import Pathway
from t2pw_slim.out.drawing import to_drawing_model


def step(ins, outs, enz=None, place=None, rev=None):
    return {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
            "enzymes": [{"name": enz}] if enz else [], "place": place, "reversible": rev, "quote": "q"}


def build(steps, regs=None, name="Hexadecanoic acid biosynthesis"):
    return merge(Pathway(name=name, organism="Arabidopsis thaliana"),
                 parse_extraction({"steps": steps, "regulations": regs or []}))


def test_cargo_given_as_objects_is_kept():
    st, why = step_from({"kind": "transport", "cargo": [{"name": "proline"}], "from_place": "cytosol",
                         "to_place": "mitochondrion", "quote": "proline is imported into mitochondria"})
    assert why == "" and st is not None and st.cargo == ["proline"]
    st, _ = step_from({"kind": "transport", "cargo": [{"name": "proline"}, "glutamate", {"coef": 1}, True, " "],
                       "quote": "q"})
    assert st is not None and st.cargo == ["proline", "glutamate"]
    pw = build([{"kind": "transport", "cargo": [{"name": "proline"}], "from_place": "cytosol",
                 "to_place": "mitochondrion", "quote": "q"}])
    assert len(pw.transports) == 1 and pw.compound(pw.transports[0].cargo[0]).name == "proline"


ACC = step(["acetyl-CoA", "HCO3-"], ["malonyl-CoA"], "ACCase", "plastid")


def test_badc_is_a_protein_node():
    pw = build([ACC], [{"regulator": "BADC", "regulator_kind": "protein", "target_enzyme": "ACCase",
                        "effect": "inhibits", "quote": "BADC proteins inhibit ACCase activity"}])
    badc = next(p for p in pw.proteins if p.name == "BADC")
    assert not any(c.name == "BADC" for c in pw.compounds)
    assert pw.regulations[0].regulator == badc.id and pw.regulations[0].target == "r1"
    drawn = to_drawing_model(pw)
    assert any(x["name"] == "BADC" for x in drawn["entities"]["proteins"])
    assert pw.check() == []


def test_regulator_kind_compound_other_and_clash():
    pw = build([ACC], [{"regulator": "palmitoyl-ACP", "target_enzyme": "ACCase", "effect": "inhibits", "quote": "q"},
                       {"regulator": "light", "regulator_kind": "other", "target_enzyme": "ACCase",
                        "effect": "activates", "quote": "q"},
                       {"regulator": "malonyl-CoA", "regulator_kind": "protein", "target_enzyme": "ACCase",
                        "effect": "inhibits", "quote": "q"}])
    names = {c.name for c in pw.compounds}
    assert {"palmitoyl-ACP", "light", "malonyl-CoA"} <= names  # no kind given: a compound, as before
    assert not any(p.name in {"light", "malonyl-CoA"} for p in pw.proteins)
    light = next(c for c in pw.compounds if c.name == "light")
    mal = next(c for c in pw.compounds if c.name == "malonyl-CoA")
    assert any(n.about == light.id and "condition" in n.text for n in pw.notes)
    assert any(n.about == mal.id and "kept as the compound" in n.text for n in pw.notes)
    assert len(pw.regulations) == 3


# hexadecanoic acid (PMID 32425958 kind of text): r2 and r9 have no stated place. r2 has stated plastid steps on both
# sides; r9 (the last step) has one only upstream, so since job 7 (F1) it stays "not stated"
HEXA = [
    ACC,                                                                                     # r1
    step(["malonyl-CoA", "ACP"], ["malonyl-ACP", "CoA"], "MCMT"),                            # r2 no place
    step(["malonyl-ACP", "acetyl-CoA"], ["acetoacetyl-ACP", "CO2"], "KASIII", "plastid"),    # r3
    step(["acetoacetyl-ACP", "NADPH"], ["3-hydroxybutyryl-ACP", "NADP+"], "KAR", "plastid"),  # r4
    step(["3-hydroxybutyryl-ACP"], ["crotonyl-ACP", "H2O"], "HAD", "plastid"),                # r5
    step(["crotonyl-ACP", "NADH"], ["butyryl-ACP", "NAD+"], "ENR", "plastid"),                # r6
    step(["butyryl-ACP", "malonyl-ACP"], ["14:0-ACP", "CO2"], "KASI", "plastid"),            # r7
    step(["14:0-ACP", "malonyl-ACP"], ["16:0-ACP", "CO2"], "KASII", "plastid"),              # r8
    step(["16:0-ACP", "H2O"], ["hexadecanoic acid", "ACP"], "FATB"),                         # r9 no place
]


def test_hexadecanoic_r2_sits_in_the_plastid_group_and_r9_is_left_open():
    pw = build(HEXA)
    assert infer(pw) == ["r2", "r9"]  # r9 is the last step: a guess from r8 (job 14)
    rx = pw.by_id()
    assert rx["r2"].place == "plastid" and rx["r2"].place_inferred
    assert any(n.about == "r2" and n.text.startswith("Place inferred") for n in pw.notes)
    assert rx["r9"].place == "plastid" and rx["r9"].place_from and not rx["r3"].place_inferred
    drawn = {x["key"]: x for x in to_drawing_model(pw)["processes"]["reactions"]}
    assert drawn["rxn_r2"]["biological_state_key"] == drawn["rxn_r3"]["biological_state_key"] == "bs_plastid"
    assert drawn["rxn_r2"]["place_basis"] == "pathway" and drawn["rxn_r9"]["place_basis"] == "pathway"
    assert drawn["rxn_r3"]["place_basis"] == "stated"
    evidence.paper_supports(pw)
    assert not any(c.name == "paper_supports_place" and c.about == "r2" for c in pw.checks)
    assert pw.check() == []
    assert Pathway.from_dict(pw.to_dict()).by_id()["r2"].place_inferred


def test_no_place_when_neighbours_disagree_or_only_side_molecules_link():
    pw = build([step(["A"], ["B"], "E1", "cytosol"), step(["B"], ["C"], "E2"), step(["C"], ["D"], "E3", "plastid"),
                step(["X", "NADPH"], ["Y"], "E4"), step(["Z"], ["NADPH"], "E5", "mitochondrion")])
    assert infer(pw) == []
    assert pw.by_id()["r2"].place is None and pw.by_id()["r4"].place is None


def test_transport_ends_count_and_inferred_places_do_not_spread():
    pw = build([{"kind": "transport", "cargo": ["B"], "from_place": "cytosol", "to_place": "plastid", "quote": "q"},
                step(["B"], ["C"], "E2"), step(["C"], ["D"], "E3", "plastid"), step(["D"], ["E"], "E4")])
    # r1: the transport brings B into the plastid (upstream) and r2 in the plastid uses C (downstream: both sides, F1)
    assert infer(pw) == ["r1", "r3"]  # r3 is the last step: one stated neighbour (r2) is a guess (job 14)
    assert pw.by_id()["r1"].place == "plastid" and pw.by_id()["r3"].place == "plastid"
    # a transport alone, at the end of the route, is a guess too (job 14)
    pw = build([{"kind": "transport", "cargo": ["B"], "from_place": "cytosol", "to_place": "plastid", "quote": "q"},
                step(["B"], ["C"], "E2")])
    assert infer(pw) == ["r1"]


def test_possible_neighbours_and_busy_compounds_set_no_place():
    poss = step(["B"], ["C"], "E2", "mitochondrion")
    poss["certainty"] = "possible"
    pw = build([step(["A"], ["B"], "E1"), poss,
                {"kind": "transport", "cargo": ["A"], "to_place": "vacuole", "certainty": "possible", "quote": "q"}])
    assert infer(pw) == []  # only a possible step and a possible transport touch r1
    # glutamate is used in the plastid and the cytosol, so it links nothing; oxaloacetate links nothing either
    pw = build([step(["aspartate", "2-oxoglutarate"], ["oxaloacetate", "glutamate"], "AspAT"),
                step(["glutamate", "NH3", "ATP"], ["glutamine", "ADP"], "GS2", "plastid"),
                step(["glutamate"], ["GABA", "CO2"], "GAD", "cytosol")])
    assert infer(pw) == []


def test_regulator_kind_does_not_depend_on_order():
    regs = [{"regulator": "BADC", "target_enzyme": "ACCase", "effect": "inhibits", "quote": "q1"},
            {"regulator": "BADC", "regulator_kind": "protein", "target_enzyme": "ACCase", "effect": "inhibits",
             "quote": "q2"}]
    for order in (regs, regs[::-1]):
        pw = build([ACC], order)
        assert [p.name for p in pw.proteins if p.name == "BADC"] == ["BADC"]
        assert not any(c.name == "BADC" for c in pw.compounds)
        assert len(pw.regulations) == 1 and len(pw.regulations[0].evidence) == 2


def test_summary_steps_neither_get_nor_give_a_place():
    pw = build([step(["glutamate"], ["proline"], "P5CS", "cytosol"),
                step(["glutamate"], ["G5P"], "P5CS"), step(["G5P"], ["P5C"]), step(["P5C"], ["proline"], "P5CR")])
    assert mark(pw) == ["r1"]
    assert infer(pw) == []  # the only placed step is the summary step


def test_gap_kinds_of_one_step_are_all_kept():
    pw = build([step(["A"], ["B"])])
    gaps.run(pw)
    kinds = {c.field for c in pw.checks if c.name == "gaps" and c.about == "r1"}
    assert {"missing_step", "missing_place", "missing_direction"} <= kinds


def test_json_punctuation_at_the_end_of_a_name_goes():
    st, why = step_from({"inputs": [{"name": "NAD+}"}, "(R)-mevalonate}],", "Hexadecanoyl-[acp}", "}"],
                         "outputs": [{"name": "(3S)-citramalyl-[acp]"}, "Ubiquinone (Q)"],
                         "enzymes": ["HMGCR)"], "quote": "see Fig. 1a)"})
    assert why == "" and st is not None
    assert [p.name for p in st.inputs] == ["NAD+", "(R)-mevalonate", "Hexadecanoyl-[acp]"]
    assert [p.name for p in st.outputs] == ["(3S)-citramalyl-[acp]", "Ubiquinone (Q)"]
    assert st.enzymes[0].name == "HMGCR" and st.quote == "see Fig. 1a)"
