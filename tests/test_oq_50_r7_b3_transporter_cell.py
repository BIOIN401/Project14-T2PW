"""OQ-50 round 7 B3: a transporter the payload locates in several places of one cell type sits in that cell type, in the drawing model and the SBML alike
(sour-taste OTOP1: "apical" and "apical membrane" of Type III cells were drawn in the cell box and written "location not stated")."""
from __future__ import annotations

from test_oq_50_one_model import _payload, _root, _species

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L

NOT_STATED = "location not stated"


def _p(cell_state=True, other_ct="Type III cells"):
    st = [{"name": "apical state", "species": "Homo sapiens", "subcellular_location": "apical", "cell_type": "Type III cells"},
          {"name": "membrane state", "species": "Homo sapiens", "subcellular_location": "apical membrane", "cell_type": other_ct}]
    if cell_state:
        st.append({"name": "cell state", "species": "Homo sapiens", "subcellular_location": "cell", "cell_type": "Type III cells"})
    return _payload(compounds=["A"], proteins=["T"], states=st, locations=("apical", "apical membrane"),
                    transports=[{"name": "A in", "cargo": "A", "transporters": ["T"]}],
                    element_locations={"compound_locations": [], "protein_locations": [{"protein": "T", "biological_state": "apical state"},
                                                                                      {"protein": "T", "biological_state": "membrane state"}]})


def _tp(p):
    return D.resolve_model(p).transports[0]["transporters"][0]["place"]


def test_several_places_of_one_cell_type_give_that_cell_type_inferred_in_model_and_sbml():
    p = _p()
    sp = _tp(p)
    assert sp.name == "Type III cells" and sp.basis == L.INFERRED and "apical" in sp.why and "apical membrane" in sp.why
    assert ("T", "Type III cells") in _species(_root(p))


def test_places_of_two_cell_types_stay_not_stated():
    p = _p(other_ct="Type II cells")
    assert _tp(p).basis == L.NOT_STATED and ("T", NOT_STATED) in _species(_root(p))


def test_no_state_for_the_cell_type_invents_none():
    p = _p(cell_state=False)
    assert _tp(p).basis == L.NOT_STATED
