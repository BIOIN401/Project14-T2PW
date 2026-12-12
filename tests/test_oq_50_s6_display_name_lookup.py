"""OQ-50 S6: the layout looks a node up by the name the drawing SHOWS; that name must resolve to its entity (it is not a row name)."""
from __future__ import annotations

from test_oq_50_one_model import _payload

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X


def test_the_shown_name_of_a_wrapper_complex_resolves_to_that_complex():
    p = _payload(extra_entities={"protein_complexes": [{"name": "Cocaine esterase", "components": [{"name": "CES2", "stoichiometry": 1}]}]},
                 reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "Cocaine esterase"}], "biological_state": "cytosol"}])
    ex = X._Exporter(build_from_payload(p, {}))
    e = ex.entity("CES2", create=False)
    assert e is not None and e.kind == "complex" and e.name == "CES2"
    assert ex.entity("Cocaine esterase", create=False) is e  # the row name still resolves
