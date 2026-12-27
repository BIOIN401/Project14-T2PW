"""Job 253: water, H+, phosphate and diphosphate stay small beside carbon, and a longer name does not make one the subject."""
from t2pw_slim.vendor.currency import is_subject
from t2pw_slim.vendor.diagram import render as R


def test_subject_is_a_name_of_its_own():
    assert not is_subject("pi", "Pyridoxal 5'-phosphate biosynthesis")
    assert not is_subject("pi", "Pentose phosphate pathway")
    assert not is_subject("ppi", "Geranyl diphosphate biosynthesis")
    assert is_subject("pi", "Phosphate metabolism")
    assert is_subject("pi", "Uptake of orthophosphate")
    assert is_subject("pi", "Inorganic phosphate transport")
    assert is_subject("coa", "Coenzyme A biosynthesis")


def _big(name, left, right):
    """The labels drawn as main molecules for one step left -> right, each (name, formula)."""
    mols = {n: {"key": n, "name": n, "formula": f} for n, f in left + right}
    ref = lambda side: [{"entity_type": "compound", "entity_key": n} for n, _ in side]  # noqa: E731
    m = R.build({"pathway": {"name": name}, "entities": {"compounds": list(mols.values())},
                 "processes": {"reactions": [{"key": "rxn_r1", "left": ref(left), "right": ref(right)}]}})
    node = m.procs[0]["node"]
    return {n.label for n in node.subs + node.prods if not n.side}


def test_inorganic_is_small_beside_carbon():
    water, pi = ("water", "H2O"), ("phosphate", "O4P")
    assert _big("x", [("ATP", "C10H16N5O13P3"), water], [("ADP", "C10H15N5O10P2"), pi]) == {"ATP", "ADP"}
    assert _big("x", [("hydrogen peroxide", "H2O2"), water], [("water", "H2O"), ("oxygen", "O2")]) == {"hydrogen peroxide", "water", "oxygen"}  # no carbon on either side: unchanged
    assert _big("Phosphate metabolism", [("glucose 6-phosphate", None)], [("glucose", None), pi]) == {"glucose 6-phosphate", "glucose", "phosphate"}
