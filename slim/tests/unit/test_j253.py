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


def test_off_the_map_is_small_while_one_stays_big():
    def big(left, right, off):
        mols = [{"key": n, "name": n, "formula": "C2"} for n in left + right]
        ref = lambda side: [{"entity_type": "compound", "entity_key": n, **({"off_map": True} if n in off else {})} for n in side]  # noqa: E731
        m = R.build({"pathway": {"name": "x"}, "entities": {"compounds": mols},
                     "processes": {"reactions": [{"key": "rxn_r1", "left": ref(left), "right": ref(right)}]}})
        node = m.procs[0]["node"]
        return {n.label for n in node.subs + node.prods if not n.side}

    assert big(["alpha", "donor"], ["beta", "spent donor"], {"donor", "spent donor"}) == {"alpha", "beta"}
    assert big(["alpha", "donor"], ["beta"], {"alpha", "donor"}) == {"alpha", "donor", "beta"}  # the map draws neither: nothing is known
    assert big(["alpha"], ["beta"], {"alpha"}) == {"alpha", "beta"}


def test_drawn_maps_and_twin_ids():
    from t2pw_slim.build.orient import _drawn, _twins, parse_kgml

    text = '<reaction id="1" name="rn:R00001" type="irreversible"><substrate id="2" name="cpd:C00001"/><product id="3" name="cpd:C00002"/></reaction>'
    kgml: dict = {}
    parse_kgml(text, kgml)
    assert _drawn(kgml, ["R00001"]) == {"C00001", "C00002"} and _drawn(kgml, ["R00002"]) == set()
    theirs = [{"NAME": ["D-Fructose;", "Levulose"]}]
    assert _twins({"C10906": ["keto-D-fructose", "d-fructose"], "C00031": ["glucose"]}, theirs) == {"C10906"}


def test_off_map_never_chooses_the_style():
    from t2pw_slim.vendor.diagram import _plain

    ir = {"processes": {"reactions": [{"left": [{"entity_key": "a", "off_map": True}], "right": [{"entity_key": "b"}]}]}}
    assert _plain(ir)["processes"]["reactions"][0]["left"] == [{"entity_key": "a"}] and ir["processes"]["reactions"][0]["left"][0]["off_map"]
    assert _plain(_plain(ir)) is not ir and _plain({"processes": {}}) == {"processes": {}}


def test_many_side_labels_on_a_step_stack():
    nodes = [R.Node(("compound", str(i)), "compound", "water") for i in range(20)]
    assert R.slot_rows(nodes) == [nodes]  # none off the map: one row
    nodes[0].offmap = True
    rows = R.slot_rows(nodes)
    assert [n for row in rows for n in row] == nodes and len(rows) > 1
    assert R.slot_width(nodes) <= R.SLOT_W and len(R.slot_rows(nodes[:2])) == 1
