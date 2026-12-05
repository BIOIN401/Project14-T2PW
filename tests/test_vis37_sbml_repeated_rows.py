"""VIS-37 fix round: a second row of one (kind, name) is the same SBML entity. It is not registered as its own entity, so it
is neither listed under t2pw:unusedEntities nor given a second undeclared species, and the merge is visible as an omission."""
import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X

NS = {"s": X.SBML_NS, "t": X.T2PW_NS}


def _payload(rows):
    return {
        "biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"}],
        "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                     "subcellular_locations": [{"name": "cytoplasm"}], "compounds": rows},
        "element_locations": {"compound_locations": []},
        "processes": {"reactions": [{"name": "r1", "inputs": ["KAPA"], "outputs": ["DTB"], "biological_state": "cyto"}],
                      "transports": [], "interactions": []}}


def _root(rows):
    return ET.fromstring(X.sbml_text(build_from_payload(_payload(rows), {})).encode("utf-8"))


def _unused(root):
    return [e.get("name") for e in root.findall("s:model/s:annotation/t:info/t:unusedEntities/*", NS)]


def test_a_second_same_name_row_is_not_its_own_unused_entity():
    root = _root([{"name": "KAPA"}, {"name": "DTB"}, {"name": "kapa"}, {"name": "DTB"}])
    assert [n for n in _unused(root) if n and n.casefold() in ("kapa", "dtb")] == []
    assert sorted(s.get("name") for s in root.findall("s:model/s:listOfSpecies/s:species", NS) if s.get("name")) == sorted(
        s.get("name") for s in _root([{"name": "KAPA"}, {"name": "DTB"}]).findall("s:model/s:listOfSpecies/s:species", NS) if s.get("name"))


def test_the_merge_is_visible_as_an_omission_and_unique_rows_are_unchanged():
    root = _root([{"name": "KAPA"}, {"name": "DTB"}, {"name": "KAPA"}])
    reasons = [o.get("reason") for o in root.findall("s:model/s:annotation/t:info/t:omissions/*", NS) if o.get("name") == "KAPA"]
    assert len(reasons) == 1 and "repeats the name of an earlier row" in reasons[0]
    plain = X.sbml_text(build_from_payload(_payload([{"name": "KAPA"}, {"name": "DTB"}]), {}))
    assert "repeats the name" not in plain
