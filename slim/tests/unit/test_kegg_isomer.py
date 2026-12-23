"""Job 102 (ERRORS.md A83): a D- name must not take the L- compound's module or map."""
from t2pw_slim.lookup.kegg_cpd import isomers, other_isomer, unmarked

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
