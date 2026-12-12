"""OQ-43: Reaction.KEYS lists `direction` and `reversible`, so the SBML export sees them (before: both fell into extras)."""

import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.clean_model.model import Reaction

SB = "{%s}" % X.SBML_NS
NS = {"s": X.SBML_NS, "t": X.T2PW_NS}


def _rx(name, **kw):
    return {"name": name, "inputs": ["A"], "outputs": ["B"], "biological_state": "cyto", "evidence": "q " + name, **kw}


def _payload():
    return {
        "biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"}],
        "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                     "subcellular_locations": [{"name": "cytoplasm"}],
                     "compounds": [{"name": "A", "provenance": "extracted"}, {"name": "B", "provenance": "extracted"}],
                     "proteins": [], "protein_complexes": []},
        "element_locations": {},
        "processes": {"reactions": [
            _rx("rev stated", provenance="extracted", reversible=True, direction="<>", reversible_evidence="A and B interconvert"),
            _rx("irrev stated", provenance="extracted", reversible=False, reversible_evidence="A is converted to B only"),
            _rx("rev no quote", provenance="extracted", reversible=True),
            _rx("direction only", provenance="extracted", direction="<>", reversible_evidence="A and B interconvert"),
            _rx("direction only 2", provenance="extracted", direction="<=>", reversible_evidence="A and B interconvert"),
            _rx("rev both no quote", provenance="extracted", reversible=True, direction="<>"),
            _rx("irrev both no quote", provenance="extracted", reversible=False, direction="<>"),
            _rx("direction no quote", provenance="extracted", direction="<>"),
            _rx("neither", provenance="extracted"),
            _rx("rev unlabelled", reversible=True)], "transports": [], "interactions": []}}


def _sbml():
    m = build_from_payload(_payload(), {"pmcid": "PMC1", "pmid": "1", "title": "t"})
    root = ET.fromstring(X.sbml_text(m).encode("utf-8"))
    return {r.get("name"): r for r in root.iter(SB + "reaction")}


def _stated(r):
    return r.find("s:annotation/t:info/t:directionStated", NS).text


def test_round_trip_keeps_both_keys():
    raw = {"name": "r", "inputs": ["A"], "outputs": ["B"], "enzymes": [], "evidence": "A becomes B.",
           "provenance": "extracted", "reversible": True, "direction": "<>", "reversible_evidence": "A and B interconvert",
           "reversible_basis": "quote"}
    r = Reaction.from_raw(raw)
    assert r.reversible.value is True and r.direction.value == "<>"
    assert "reversible" not in r.extras and "direction" not in r.extras and r.extras["reversible_basis"] == "quote"
    assert r.reversible.prov.label == "paper" and r.direction.prov.label == "paper"
    assert r.to_raw() == raw


def test_stated_reversible_true_is_written_true_and_stated():
    r = _sbml()["rev stated"]
    assert r.get("reversible") == "true" and _stated(r) == "true"
    assert r.find("s:annotation/t:info/t:directionEvidence", NS).text == "A and B interconvert"


def test_explicit_false_is_stated_false():
    r = _sbml()["irrev stated"]
    assert r.get("reversible") == "false" and _stated(r) == "true"


def test_neither_key_unchanged():
    r = _sbml()["neither"]
    assert r.get("reversible") == "false" and _stated(r) == "false"


def test_value_on_a_row_the_paper_does_not_back_is_not_stated():
    r = _sbml()["rev unlabelled"]
    assert r.get("reversible") == "false" and _stated(r) == "false"


def test_keys_union_of_oq_43_and_oq_70():
    """Dropping either side's entries (OQ-43: direction, reversible; OQ-70: reversible_evidence) fails here and in the export tests."""
    assert {"direction", "reversible", "reversible_evidence", "stated_stoichiometry", "stoichiometry_evidence"} <= set(Reaction.KEYS)


def test_merged_reversible_step_reaches_sbml_with_paper_provenance():
    r = _sbml()["rev stated"]
    assert r.get("reversible") == "true" and _stated(r) == "true"
    assert Reaction.from_raw(_rx("x", provenance="extracted", reversible=True, reversible_evidence="q")).reversible.prov.label == "paper"


def test_reversible_without_its_quote_stays_not_stated():
    r = _sbml()["rev no quote"]
    assert r.get("reversible") == "false" and _stated(r) == "false"


def test_direction_both_ways_with_its_quote_exports_reversible():
    for n in ("direction only", "direction only 2"):
        r = _sbml()[n]
        assert r.get("reversible") == "true" and _stated(r) == "true"


def test_direction_both_ways_without_a_quote_is_not_stated():
    """OQ-70 rule: no quote, not stated. `direction` must not carry what `reversible` may not."""
    # OQ-72 ruling: the SBML follows the drawing. An unquoted "<>" is drawn two-way: reversible="true", directionStated=false (and a note);
    # a row drawn one-way (reversible: false beats "both") stays false.
    for n, rev in (("rev both no quote", "true"), ("irrev both no quote", "false"), ("direction no quote", "true")):
        r = _sbml()[n]
        assert r.get("reversible") == rev and _stated(r) == "false"
