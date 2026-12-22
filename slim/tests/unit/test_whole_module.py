"""Job 72: a further module of the pathway's name is read only when the organism has it whole."""
from t2pw_slim.lookup.kegg_cpd import whole


def module(*lines):
    return "ENTRY       M00000            Pathway   Module\nNAME        Foo\n" + "".join(
        ("REACTION    " if i == 0 else "            ") + x + "\n" for i, x in enumerate(lines)) + "///\n"


ROUTE = module("R00001  C00001 -> C00002", "R00002,R00003  C00002 -> C00003", "R00004  C00003 -> C00004")  # R00004: no ortholog


def test_every_step_with_orthologs_needs_a_gene():
    assert whole(ROUTE, {"R00001": True, "R00002": False, "R00003": True})
    assert not whole(ROUTE, {"R00001": True, "R00002": False, "R00003": False})
    assert not whole(ROUTE, {"R00001": False, "R00002": True})


def test_a_line_that_cannot_be_read_means_not_whole():
    assert not whole(module("R00001  C00001 -> C00002", "R00002+R00003,R00005  C00002 -> C00003"), {"R00001": True})


def test_no_steps_or_no_ortholog_listed_is_not_known_to_be_whole():
    assert not whole(module(), {"R00001": True})
    assert not whole(ROUTE, {})
    assert not whole(ROUTE, {"R00009": True})
