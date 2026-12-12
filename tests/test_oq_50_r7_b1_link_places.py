"""OQ-50 round 7 (review 4) B1 a link with neither end drawn keeps the places the paper states."""
from __future__ import annotations

from test_oq_50_one_model import _payload, _root, _species

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L

NOT_STATED = "location not stated"


def _link(locs, context=None):
    p = _payload(compounds=["A"], proteins=["X", "Y"], context=context,
                 element_locations={"compound_locations": [], "protein_locations": [{"protein": n, "biological_state": b} for n, b in locs]},
                 interactions=[{"name": "X acts on Y", "left": "X", "right": "Y", "type": "activation"}])
    return p


def test_a_link_with_neither_end_drawn_keeps_each_ends_stated_place():
    p = _link([("X", "mito"), ("Y", "cytosol")])
    ix = D.resolve_model(p).interactions[0]
    assert (ix["left_place"].name, ix["left_place"].basis) == ("mitochondrion", L.STATED)
    assert (ix["right_place"].name, ix["right_place"].basis) == ("cytosol", L.STATED)
    assert ("X", "mitochondrion") in _species(_root(p)) and ("Y", "cytosol") in _species(_root(p))


def test_a_link_with_neither_end_drawn_and_nothing_stated_is_not_stated():
    p = _link([])
    ix = D.resolve_model(p).interactions[0]
    assert ix["left_place"].place is None and ix["right_place"].place is None
    assert ("X", NOT_STATED) in _species(_root(p))
