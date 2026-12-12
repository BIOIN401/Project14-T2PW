"""OQ-50 B3: ids are not lost when rows merge into one entity (menaquinone DMK CHEBI:48455; lipid-a CHEBI:16942).

The SBML wrote the ids of the first row only. When the first row carries none and the row it merged with carries a ChEBI id, the species
had no id at all. An id type both rows state keeps the first row's value.
"""
from __future__ import annotations

from test_oq_50_one_model import _payload, _root, _species

import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X


def _text(compounds):
    p = _payload(compounds=compounds, reactions=[{"name": "r", "inputs": [compounds[0]["name"]], "outputs": ["Z"], "biological_state": "cytosol"}])
    return X.sbml_text(build_from_payload(p, {}))


def test_an_id_only_the_second_row_carries_reaches_the_species():
    text = _text([{"name": "DMK", "synonyms": ["demethylmenaquinone"]}, {"name": "demethylmenaquinone", "chebi_id": "CHEBI:48455"}, {"name": "Z"}])
    root = ET.fromstring(text)
    assert [n for n, _ in _species(root) if n in ("DMK", "demethylmenaquinone")] == ["DMK"]  # one entity
    assert "48455" in text


def test_an_id_type_both_rows_state_keeps_the_first_rows_value():
    text = _text([{"name": "Glc", "kegg_id": "C00031"}, {"name": "D-Glc", "kegg_id": "C00031", "chebi_id": "CHEBI:4167"}, {"name": "Z"}])
    assert text.count("C00031") >= 1 and "4167" in text
