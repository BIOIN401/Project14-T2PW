"""Job 79: a name that says neither making nor breaking takes a module by its product only when the module is a biosynthesis."""
from t2pw_slim.lookup.kegg import modules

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
