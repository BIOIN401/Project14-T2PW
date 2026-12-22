"""Job 79: a name that says neither making nor breaking takes a module by its product only when the module is a biosynthesis."""
from t2pw_slim.lookup.kegg import modules
from t2pw_slim.lookup.kegg_cpd import rivals

ROWS = [["M00045", "Histidine degradation, histidine => N-formiminoglutamate => glutamate"],
        ["M00529", "Denitrification, nitrate => nitrogen"],
        ["M00133", "Polyamine biosynthesis, arginine => agmatine => putrescine => spermidine"],
        ["M01069", "Nitrogen cycle"]]


def picked(name):
    return [m for m, _ in modules(ROWS, name)]


def test_product_alone_needs_a_biosynthesis_module():
    assert picked("Glutamate Metabolism") == []
    assert picked("Nitrogen Metabolism") == ["M01069"]
    assert picked("Spermidine Metabolism") == ["M00133"]
    assert picked("Histidine Metabolism") == ["M00045"]  # by subject
    assert picked("Spermidine biosynthesis") == ["M00133"]


def module(*steps):
    return "ENTRY       M00000\nNAME        Foo\n" + "".join(("REACTION    " if i == 0 else "            ") + x + "\n" for i, x in enumerate(steps)) + "///\n"


def test_a_part_module_with_the_start_of_a_whole_one_is_skipped():
    texts = {"reductive": module("R00977  C00106 -> C00429", "R02269  C00429 -> C02642"),
             "rut": module("R09936  C00106 -> C20231")}
    assert rivals("break", {"rut"}, texts) == {"reductive"}
    assert rivals("break", set(), texts) == set()  # none whole: the first with a gene, as before


def test_a_longer_module_is_kept_beside_a_whole_piece_of_it():
    texts = {"to_spermidine": module("R00566  C00062 -> C00179", "R01920  C00134 -> C00315"),
             "to_putrescine": module("R00551  C00062 -> C00077", "R00670  C00077 -> C00134")}
    assert rivals("make", {"to_putrescine"}, texts) == set()  # the ends differ: spermidine and putrescine
