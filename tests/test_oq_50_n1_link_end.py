"""OQ-50 round 4 N1: a link end drawn nowhere else takes no place from its partner.

irinotecan: lopinavir and sorafenib (regulators the payload places nowhere) sat in "liver" because the end borrowed its partner's place, and the
SBML wrote them in that compartment with no label. Now both outputs say "location not stated", with basis not_stated on the link.
"""
from __future__ import annotations

from test_oq_50_one_model import NOT_STATED, NS, _drawing, _payload, _root, _species

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L


def _p():
    return _payload(compounds=["A", "B", "lopinavir"],
                    reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "mito"}],
                    interactions=[{"name": "lopinavir inhibits A", "left": "lopinavir", "right": "A", "type": "inhibition"}])


def test_an_end_drawn_nowhere_else_is_not_stated_not_its_partners_place():
    ix = D.resolve_model(_p()).interactions[0]
    assert ix["left_place"].basis == L.NOT_STATED and ix["left_place"].place is None
    assert ix["right_place"].name == "mitochondrion"  # the partner keeps the place its step states


def test_the_sbml_writes_the_end_in_location_not_stated_and_labels_the_link():
    root = _root(_p())
    assert ("lopinavir", NOT_STATED) in _species(root)
    ix = root.find(".//{*}interaction")
    bases = {b.get("side"): b.get("basis") for b in ix.findall("{*}placeBasis")}
    assert bases == {"source": L.NOT_STATED, "target": L.STATED}


def test_the_drawing_puts_the_end_in_the_not_stated_state():
    dm = _drawing(_p())
    st = {s["key"]: s for s in dm["biological_states"]}
    link = dm["processes"]["interactions"][0]
    assert st[link["left_biological_state_key"]]["place_basis"] == L.NOT_STATED
