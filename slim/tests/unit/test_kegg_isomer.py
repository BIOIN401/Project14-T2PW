"""Job 102 (ERRORS.md A83): a D- name must not take the L- compound's module or map."""
from t2pw_slim.llm.agent_ground import Seen, ground
from t2pw_slim.llm.schema import step_from
from t2pw_slim.lookup.kegg_cpd import isomers, other_isomer, other_mark, unmarked

ARG = ("cpd:C00062\tL-Arginine; (S)-2-Amino-5-guanidinovaleric acid\n"
       "cpd:C00792\tD-Arginine; D-2-Amino-5-guanidinovaleric acid\ncpd:C02385\tArginine\n")


def test_marks_and_anomers():
    assert unmarked("UDP-alpha-D-galactose") == ("udp galactose", ["d"])
    assert unmarked("DL-Arginine") == ("arginine", ["dl"])
    assert unmarked("Vitamin D") == ("vitamin d", [])


def test_the_compound_the_name_writes_and_the_other_one():
    assert isomers("d-arginine", ARG) == ({"C00792"}, {"C00062"})
    assert isomers("l-arginine", ARG) == ({"C00062"}, {"C00792"})
    sugar = "cpd:C00124\tD-Galactose\ncpd:C00984\talpha-D-Galactose\ncpd:C01825\tL-Galactose\n"
    assert isomers("d-galactose", sugar) == ({"C00124", "C00984"}, {"C01825"})


def test_a_name_with_no_mark_asks_nothing():
    for name in ("Galactose degradation", "Vitamin D biosynthesis", "DL-Lactate metabolism"):
        assert other_isomer(None, name, "get/M00001") is False


def test_fewer_marks_than_kegg_writes_is_not_the_other_isomer():
    heptose = "cpd:C06398\tADP-L-glycero-D-manno-heptose\ncpd:C06397\tADP-D-glycero-D-manno-heptose\n"
    assert isomers("adp-glycero-d-manno-heptose", heptose) == (set(), set())


def test_a_d_name_is_never_an_l_name_and_an_unmarked_one_still_matches():
    assert other_mark("D-alanine", ["L-Alanine", "Pyruvate"]) and other_mark("l-serine", ["D-Serine"])
    assert other_mark("O-phospho-D-serine", ["O-Phospho-L-serine"])  # a mark inside the name
    assert other_mark("L-alanyl-D-alanine", ["D-Alanyl-D-alanine"])  # two marks
    for name, names in (("galactose", ["D-Galactose"]), ("D-galactose", ["alpha-D-Galactose"]), ("D-galactose", ["Galactose"]),
                        ("DL-alanine", ["L-Alanine"]), ("D-alanine", ["DL-Alanine"]), ("D-alanine", ["L-Alanine", "D-Alanine"]),
                        ("ADP-glycero-D-manno-heptose", ["ADP-L-glycero-D-manno-heptose"]), ("beta-alanine", ["L-Alanine"])):
        assert not other_mark(name, names), (name, names)


def test_an_id_of_the_other_isomer_does_not_ground_a_step_and_a_racemase_does():
    parts = {"R00401": ["L-Alanine", "D-Alanine"], "R00258": ["L-Alanine", "2-Oxoglutarate", "Pyruvate", "L-Glutamate"]}
    seen = Seen(lines={k: k for k in parts}, parts=parts)
    st = lambda a, b: step_from({"inputs": [a], "outputs": [b], "certainty": "stated"})[0]  # noqa: E731
    v = ground(st("D-alanine", "pyruvate"), {"id": "R00258"}, seen)
    assert v.status == "possible" and "other D or L form of D-alanine" in v.reasons[0] and v.evidence[0].kind == "common_sense"
    assert ground(st("alanine", "pyruvate"), {"id": "R00258"}, seen).status == "filled"
    assert ground(st("L-alanine", "D-alanine"), {"id": "R00401"}, seen).status == "filled"
