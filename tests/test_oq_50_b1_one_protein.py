"""OQ-50 B1: only a true one-protein wrapper takes its protein's name.

coenzyme-a "ECF transporter" (one component "EcfT", a bare string) and chlorophyll "Mg-Proto ME cyclase" (one component "LCAA") were
shown as "EcfT" / "LCAA": a subunit is not the complex. A wrapper (one component, stoichiometry 1, a real name) still shows the protein.
"""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload, _root, _species

from t2pw.vision.checks.output_checks import _carried_names


def _names(components, cname="ECF transporter"):
    p = _payload(extra_entities={"protein_complexes": [{"name": cname, "components": components}]},
                 reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": cname}], "biological_state": "cytosol"}])
    shown = [e["name"] for e in _drawing(p)["entities"]["protein_complexes"]]
    return shown, [n for n, _ in _species(_root(p)) if n not in ("A", "B")]


def test_a_subunit_is_not_the_complex_in_either_output():
    for comps in (["EcfT"], [{"name": "EcfT"}], [{"name": "EcfT", "stoichiometry": 2}]):
        assert _names(comps) == (["ECF transporter"], ["ECF transporter"]), comps


def test_a_true_one_protein_wrapper_shows_the_protein_in_both_outputs():
    assert _names([{"name": "CES2", "stoichiometry": 1}], "Cocaine esterase") == (["CES2"], ["CES2"])


def test_the_unknown_placeholder_is_never_a_name():
    from t2pw.vision.drawing_model import one_protein
    assert one_protein({"components": [{"name": "Unknown", "stoichiometry": 1}]}) == ""
    assert _names([{"name": "Unknown", "stoichiometry": 1}], "glutamine synthetase")[0] == ["glutamine synthetase"]


def test_the_names_check_carries_the_component_only_for_a_wrapper():
    assert "LCAA" not in _carried_names({"name": "Mg-Proto ME cyclase", "components": ["LCAA"]})
    assert "CES2" in _carried_names({"name": "Cocaine esterase", "components": [{"name": "CES2", "stoichiometry": 1}]})
