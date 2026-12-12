"""VIS-31: t2pw:statedCounts reports how much direction and stoichiometry the paper stated, from what was written."""

import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.clean_model.model import frozen

NS = {"s": X.SBML_NS, "t": X.T2PW_NS}


def _model():
    p = {
        "biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"}],
        "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                     "subcellular_locations": [{"name": "cytoplasm"}],
                     "compounds": [{"name": "A"}, {"name": "B"}], "proteins": [], "protein_complexes": []},
        "processes": {
            "reactions": [{"name": "A to B", "inputs": ["A"], "outputs": ["B"], "biological_state": "cyto"},
                          {"name": "B to A", "inputs": ["B"], "outputs": ["A"], "biological_state": "cyto"}],
            "transports": [{"name": "A export", "cargo": "A", "from_biological_state": "cyto"}],
        },
    }
    return build_from_payload(p, {"pmcid": "PMC1", "pmid": "123", "title": "t"})


def _counts(m):
    text = X.sbml_text(m)
    root = ET.fromstring(text.encode("utf-8"))
    c = root.find("s:model/s:annotation//t:statedCounts", NS)
    return text, {k: int(v) for k, v in c.attrib.items()}


def test_all_unstated():
    text, c = _counts(_model())
    assert c == {"reactions": 3, "directionStated": 0, "speciesReferences": 6, "stoichiometryStated": 0, "stoichiometryFromDatabase": 0}  # OQ-70: + the database-sourced count
    assert "stoichiometry=" not in text
    assert "Direction stated for 0 of 3 reactions and transports; stoichiometry stated for 0 of 6 participant references, taken from a database record for 0 more." in text


def test_one_direction_one_stoichiometry_stated():
    m = _model()
    m.reactions[1].reactants[0].stoichiometry = frozen(2, "paper")
    m.reactions[1].reversible = frozen(True, "paper")
    text, c = _counts(m)
    assert c == {"reactions": 3, "directionStated": 1, "speciesReferences": 6, "stoichiometryStated": 1, "stoichiometryFromDatabase": 0}
    assert text.count('stoichiometry="') == 1
    assert "Direction stated for 1 of 3 reactions and transports; stoichiometry stated for 1 of 6 participant references, taken from a database record for 0 more." in text
